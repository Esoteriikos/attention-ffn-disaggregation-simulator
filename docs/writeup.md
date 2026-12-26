# When does splitting attention from the experts pay?

## The question

A mixture-of-experts model has two kinds of layer that want different things. Attention in decode is bound by memory bandwidth, because every token reads its KV cache. The experts are bound by batch size, because an expert that receives few tokens still has to read all its weights. Attention-FFN disaggregation puts the two on different GPUs, so that many attention GPUs feed one expert pool. The price is a network round trip at every layer of every step.

Papers report anything from a 30% loss to a 40% gain for this design. This project builds one model that covers it and its two rivals, co-located serving and prefill-decode disaggregation, counts the network for all three, and asks which wins for a given model, pool, workload and latency target.

## The design

**Cost of a layer.** Each part takes the longer of its arithmetic time and its memory time, plus fitted overheads: a fixed time per attention layer, a fixed time per exchange, an efficiency for expert arithmetic, and a skew that sets how much busier the busiest expert GPU is than the average one.

**Network.** Every flow is routed over NVLink, network cards and spine uplinks for the GPUs it runs between. The transfer time is that of the busiest link. Instances see each other's traffic on the spine, and KV transfers take their share of each network card. Rail-optimised and top-of-rack fabrics, oversubscription, hashing, spraying, NVLink forwarding and scattered nodes are all modelled.

**Two layers.** A closed-form search ranks placements. A discrete-event simulator then plays requests through the winners. They share the cost functions but not the queueing, so running both catches mistakes: it exposed four errors in prefill cost and three in KV transfers while the project was being built.

## Against GPU measurements

`uv run afdsim validate`, results in [validation.json](../results/validation.json). Positive means the model's number is higher than the measured one. The measurements come from FastAFD ([2611.07149](https://arxiv.org/abs/2611.07149), GB200 NVL72) and Step-3 ([2507.19427](https://arxiv.org/abs/2507.19427), H800).

| Measured on GPUs | Rows | Model | Mean error | Mean absolute error | Worst |
|---|---|---|---|---|---|
| Attention-FFN decode step, GB200 | 41 | roofline only | -18.5% | 18.5% | -37.3% |
| | | overheads fitted on the other model | +2.8% | 5.2% | -19.4% |
| Co-located vLLM throughput, GB200 | 30 | roofline only | +41.5% | 41.5% | +108.2% |
| | | overheads fitted on the other model | +1.8% | 4.3% | +19.0% |
| Step-3 serving throughput, H800 | 3 | roofline only | +57.1% | 57.1% | +71.5% |
| | | overheads fitted on GB200 | -2.9% | 3.3% | -6.3% |

A bare roofline flatters co-located serving about twice as much as attention-FFN serving, which is enough to pick the wrong winner. The fitted overheads remove most of that bias.

**How independent are these errors?** The GB200 rows cover two models. Each row is predicted with overheads fitted only on the other model. That makes the fit held out, but the choice of what to fit was not: ten variants were compared on the same held-out error (`uv run afdsim calibrate --variants`, [calibration.json](../results/calibration.json)). The chosen one ties with two others within 0.2 points and was picked because the source paper describes its expert kernel that way. The H800 rows are in no fit, but they are not a blind test either. The first attempt was 49% too low, because the model gave each GPU its own experts while Step-3 splits experts across the 8 GPUs of a server. The layout was corrected after seeing that error.

**Does it pick the same winner?** The table shows what was measured against what the model predicts with overheads fitted on the other model.

| Workload | Best attention-to-FFN ratio, measured / model | Best co-located width, measured / model | Attention-FFN speedup, measured / model |
|---|---|---|---|
| MiniMax-M2.5 4K | 9 / 11 | 32 / 16 | 1.005 / 1.137 |
| MiniMax-M2.5 8K | 15 / 17 | 32 / 32 | 1.024 / 1.084 |
| MiniMax-M2.5 16K | 17 / 17 | 32 / 64 | 1.022 / 1.038 |
| Qwen3-235B-A22B 4K | 5 / 3 | 16 / 16 | 1.063 / 0.996 |
| Qwen3-235B-A22B 8K | 7 / 5 | 16 / 16 | 1.098 / 1.033 |
| Qwen3-235B-A22B 16K | 11 / 9 | 32 / 32 | 1.171 / 1.043 |

The model puts attention-FFN ahead in five of the six cases where it was measured ahead, and calls the sixth a tie. A single speedup can be off by 13 points. Differences smaller than that are not decided by this model.

**Against the papers' own arithmetic** the largest error is 3.0% over 53 rows from three papers. In the GB200 worked example of AFD-Ledger ([2608.04502](https://arxiv.org/abs/2608.04502)) both step times are within 4%, while the time of the expert stage alone is 13% low.

## Against AIConfigurator

AIConfigurator 0.12.0 is NVIDIA's planner. It interpolates kernels profiled on the target GPU, ships GB200 tables, and models attention-FFN serving, which makes it the strongest existing tool for this question. `scripts/compare_aiconfigurator.py` gives both tools the same published GB200 runs. Results are in [aiconfigurator.json](../results/aiconfigurator.json). afdsim is scored only on the rows AIConfigurator can predict, so the two columns always cover the same runs.

| Runs | AIConfigurator kernel tables | Rows it covers | AIConfigurator, mean error / mean absolute error | afdsim, same rows |
|---|---|---|---|---|
| Attention-FFN | vLLM 0.24 | 41 of 41 | -77.6% / 77.6% | -2.4% / 5.0% |
| | vLLM 0.24, BF16 projections | 41 of 41 | -26.0% / 26.9% | -2.4% / 5.0% |
| | TensorRT-LLM 1.3.0rc20 | 41 of 41 | -15.2% / 15.5% | -2.4% / 5.0% |
| Co-located | vLLM 0.24 | 18 of 30 | -60.2% / 60.2% | +0.6% / 4.2% |
| | vLLM 0.24, BF16 projections | 18 of 30 | -13.3% / 19.0% | +0.6% / 4.2% |
| | TensorRT-LLM 1.3.0rc20 | 6 of 30 | +5.3% / 5.7% | +3.2% / 4.9% |

What the comparison does and does not show:

- **It is not a level contest.** afdsim's overheads come from the same paper as the runs, though from the other model. AIConfigurator's tables were collected independently of these runs, on other framework versions than the vLLM 0.31.0 that was measured.
- **Where its tables fit the software, AIConfigurator is as good.** On 4-GPU co-located instances the two are level. At one attention node per expert node it predicts 2,369 tokens/s per GPU for MiniMax-M2.5 at 4K against 2,341 measured.
- **Its attention-FFN error grows with the ratio.** At nine attention nodes per expert node it predicts 3,046 against 4,118 measured. It charges the expert stage at the speed of a standard expert kernel, while the measured system wrote a faster one that streams tokens through.
- **Its default vLLM setting is far off** ([details](upstream.md)) because the table charges two small FP8 projections about 41 ms per step for MiniMax-M2.5 at 4K. The paper measured 3.8 ms for all kernels of that kind together.
- **It has no all-to-all data for experts spread over more than one node** for Qwen3-235B, and none for either model with TensorRT-LLM. For MiniMax-M2.5 on vLLM it falls back to 4-GPU data.
- **It covers far more than afdsim does**: dozens of models and GPUs, three serving frameworks, and deployment files.

## Which design wins

Predicted output tokens per second per GPU, at most 50 ms per output token and no resource above 90% busy:

| Model and pool | Prompt / output | Co-located | Prefill-decode | Attention-FFN |
|---|---|---|---|---|
| DeepSeek-V3, 64 H800 | 1024 / 256 | 1023 | **1109** | 740 |
| DeepSeek-V3, 64 H800 | 8192 / 1024 | 287 | **409** | 273 |
| Qwen3-235B, 72 GB200 | 1024 / 256 | 4499 | **5722** | **5722** |
| Qwen3-235B, 72 GB200 | 8192 / 1024 | 1712 | 1959 | **2081** |

The event simulator, given Poisson arrivals at each of these capacities, serves between 98% and 103% of the load in all twelve cases and stays inside both latency targets.

- **On 64 H800s, attention-FFN loses clearly.** DeepSeek-V3 needs 16 GPUs per instance. Attention-FFN spends 32 of 64 GPUs on decode, which leaves two prefill instances against three for prefill-decode, and prefill is the limit. At 128 GPUs the gap closes to 925 against 1109.
- **On GB200, attention-FFN and prefill-decode are level or within 6%**, well inside the error above. The model does not settle that pair. Its co-located result is 18% to 21% behind the best, which is a little more than the largest error on a single speedup.

**Two mistakes that decided the answer.** Until the load test was written, this section said that co-located serving won on H800:

- The search kept prefill GPUs and KV links under 80% busy, and gave co-located instances no such margin. The load test showed prefill-decode holding 25% more than predicted while co-located fell 5% short. All kinds now share one 90% rule.
- A fraction of a prompt was priced as a short prompt. Attention costs more the further into a prompt a token is, so this flattered co-located serving on long prompts, by 60% at 8192 tokens.

## What the network changes

`uv run afdsim network --gpus 128`, predicted tokens/s per GPU:

| Fabric between nodes | DeepSeek-V3, H800: co-located / prefill-decode / attention-FFN | Kimi K2, H100: co-located / prefill-decode / attention-FFN |
|---|---|---|
| Rail-optimised, 1:1 | 1023 / **1109** / 925 | 684 / **792** / 528 |
| Racks, packed, 4:1 | 1023 / **1109** / 925 | 684 / **792** / 492 |
| Racks, scattered, 1:1, sprayed | 1017 / **1108** / 924 | 680 / **791** / 527 |
| Racks, scattered, 1:1, hashed | 859 / **945** / 881 | 616 / **686** / 522 |
| Racks, scattered, 2:1, hashed | 719 / 768 / **870** | 444 / **501** / 411 |
| Racks, scattered, 4:1, hashed | 618 / 683 / **759** | 302 / **335** / 291 |

- **Attention-FFN takes the lead on oversubscribed, scattered racks** for DeepSeek-V3, by 13% at 2:1 and 11% at 4:1. Its micro-batches hide a slower exchange behind other work, and a co-located decode step has nothing to hide it behind. The event simulator confirms the 2:1 case at full load ([results](../results/search-deepseek-v3-h800-scattered-2to1.json)). The lead is about the size of the largest error on a single speedup, so it is a case to measure and not a proven win.
- **Kimi K2 does not switch.** Its attention-FFN group needs 64 of the 128 GPUs, which leaves too little prefill.
- **Where the nodes sit matters more than the fabric.** The best placements fit inside one rack, so an oversubscribed spine costs nothing until the scheduler scatters their nodes.
- **Hashing alone costs 15%** on a scattered placement at 1:1. Spraying the same flows wins it back.

An earlier version counted every co-located instance as sending at the same moment and ignored prefill traffic next to decode. That made the split designs look 23% to 43% better on scattered racks. Each instance now sees the traffic its neighbours really send.

## How much the assumptions matter

`uv run afdsim sensitivity` changes one assumption at a time and searches again ([H800](../results/sensitivity-deepseek-v3-h800.json), [GB200](../results/sensitivity-qwen3-235b-gb200.json)), at 1024 / 256.

| Changed | DeepSeek-V3, 64 H800: co-located / prefill-decode / attention-FFN | Qwen3-235B, 72 GB200: co-located / prefill-decode / attention-FFN |
|---|---|---|
| Nothing | 1023 / **1109** / 740 | 4499 / **5722** / **5722** |
| Link latency x0 | 1038 / **1114** / 742 | 4616 / **5762** / **5762** |
| Link latency x5 | 966 / **1092** / 728 | 4004 / 5566 / **5594** |
| Exchange overhead x0.5 | 1081 / **1124** / 750 | 5184 / **6304** / 6242 |
| Exchange overhead x2 | 899 / **1040** / 702 | 3396 / **5168** / 3972 |
| Expert skew x0.5 | 1067 / **1155** / 770 | 4948 / 6180 / **6208** |
| Expert skew x2 | 955 / **1028** / 686 | 4166 / **5374** / 4031 |
| Expert compute efficiency x0.5 | 793 / **935** / 740 | 3079 / **4402** / 3331 |

- **Link latency hardly matters.** Going from none to five times the value moves the split designs by 2% to 3% and co-located serving by 7% to 13%. The time spent around an exchange is far longer than the time on the wire: 71 us against 3 to 6 us. Borrowing latencies between link generations is therefore a small risk.
- **The winner on H800 does not change** in any of the 16 changes.
- **On GB200 the top two swap places freely.** Attention-FFN leads in 4 of the 16 changes by at most 2%, and falls 23% to 25% behind when exchanges, skew or expert kernels are twice as bad. It depends on fast exchanges and fast experts more than its rivals do.

## Load and failure

`uv run afdsim stress` takes the best placement of each kind for DeepSeek-V3 on 128 H800s at 1024 / 256 ([results](../results/stress-deepseek-v3-h800.json)). Output lengths vary around their mean.

**Load.** All three serve what is offered up to the predicted capacity, with the 99th percentile of time to first token below 0.2 s.

| Offered, share of predicted capacity | Co-located: served / p99 time to first token | Prefill-decode | Attention-FFN |
|---|---|---|---|
| 100% | 100% / 0.15 s | 100% / 0.19 s | 100% / 0.19 s |
| 110% | 107% / 2.3 s | 110% / 0.45 s | 110% / 0.46 s |
| 125% | 107% / 14.8 s | 111% / 12.6 s | 111% / 12.7 s |

Past saturation throughput holds level and the queue grows for as long as the overload lasts. Nothing sheds load, so a real deployment needs admission control in front of it.

**Failure.** One instance is lost for 60 s at 70% load. Its KV cache is gone, so its requests move to another instance and recompute their prompt and all tokens so far.

| Kind | Lost | Tokens served during the outage | Requests restarted | First tokens later than 1 s | Longest pause |
|---|---|---|---|---|---|
| Co-located | 1 of 8 instances | 101% | 392 | 0.4% | 0.9 s |
| Prefill-decode | 1 of 6 prefill | 101% | 0 | 0% | 0.1 s |
| | 1 of 2 decode | 86% | 1,736 | 3.3% | 8.8 s |
| Attention-FFN | 1 of 5 prefill | 100% | 0 | 0% | 0.1 s |
| | 1 of 32 attention GPUs | 100% | 110 | 0% | 0.4 s |
| | the expert GPUs | 0.4% | 0 | 0% | 60.1 s |

- **Attention-FFN has the smallest and the largest blast radius.** Losing an attention GPU is the mildest failure of all. Losing any of the 16 expert GPUs stops every response in the group until they are back. A deployment needs a second group or a spare expert pool, and neither is counted in the throughput above.
- **It loses no work, though.** Expert GPUs hold no request state, so nothing is recomputed.

## What was rejected

- **Packet-level network simulation.** The busiest-link time agrees with a max-min fair flow simulation within 1% and costs far less. It leaves out effects inside a switch.
- **A fixed cost per exchange partner.** It needed 0.55 us for one model and 2.09 us for the other, so it was not a property of the network.
- **Fitting on co-located throughput alone.** Batches that fill the KV cache make attention time almost constant, so several sets of overheads fit equally well. One model's attention-FFN runs are needed as well.
- **Splitting experts across a node for attention-FFN only.** It would have favoured that design, so all three may do it.
- **An event per layer per micro-batch.** About 700 events per decode step for no change in the answer.

## Still to be measured

All measurements above come from other people's papers. Three scripts take new ones, described in the [GPU runbook](gpu-runbook.md): the links and expert exchanges of a node pair, a real decode step in both layouts, and vLLM serving co-located and prefill-decode. The first tests the network model, which so far agrees only with a flow simulation. The other two test the ranking.

The exchange and decode-step scripts were checked with four CPU processes on small shapes. In that check the distributed expert layer returns the same sums as a plain loop over the experts.

## Limits

- **Close calls are not settled.** See the 13-point error on a single speedup.
- **Calibrated on two models and one GPU generation.** The H800 check is three rows. No paper used here publishes co-located or prefill-decode throughput on H800, so the ranking there has no measurement behind it.
- **Some link latencies are borrowed.** They are measured for H800 NVLink, NDR InfiniBand and 400G Ethernet ([2505.09343](https://arxiv.org/abs/2505.09343)). Other generations reuse those values, and PCIe is assumed.
- **Failures are clean.** An instance is lost at once, detected at once and back after a fixed time. Restarting a communication group after a member dies is not charged.
- **Work is spread evenly over the GPUs of an instance.** One long prompt on one GPU is not modelled.
- **Prefill always runs co-located**, and speculative decoding is left out.
