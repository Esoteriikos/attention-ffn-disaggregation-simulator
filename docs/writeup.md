# When does splitting attention from the experts pay?

## The question

A mixture-of-experts model has two kinds of layer that want different things. Attention in decode is bound by memory bandwidth, because every token reads its KV cache. The experts are bound by batch size, because an expert that receives few tokens still has to read all its weights. Attention-FFN disaggregation puts the two on different GPUs, so that many attention GPUs feed one expert pool. The price is a network round trip at every layer of every step.

Papers report anything from a 30% loss to a 40% gain for this design. This project builds one model that covers it and its two rivals, co-located serving and prefill-decode disaggregation, counts the network for all three, and asks which wins for a given model, pool, workload and latency target.

## The design

**Cost of a layer.** Each part takes the longer of its arithmetic time and its memory time, plus fitted overheads: a fixed time per attention layer, a fixed time per exchange, an efficiency for expert arithmetic, and a skew that sets how much busier the busiest expert GPU is than the average one.

**Network.** Every flow is routed over NVLink, network cards and spine uplinks for the GPUs it runs between. The transfer time is that of the busiest link. Instances see each other's traffic on the spine, and KV transfers take their share of each network card. Rail-optimised and top-of-rack fabrics, oversubscription, hashing, spraying, NVLink forwarding and scattered nodes are all modelled. Link latencies are DeepSeek's measurements for H800 NVLink, NDR InfiniBand and 400G Ethernet ([2505.09343](https://arxiv.org/abs/2505.09343)). Other link generations use the same values, and PCIe is set to 5 us.

**Two layers.** A closed-form search ranks placements. A discrete-event simulator then plays requests through the winners. They share the cost functions but not the queueing, so each checks the other.

## Against GPU measurements

`uv run afdsim validate`, results in [validation.json](../results/validation.json). Positive means the model's number is higher than the measured one. The measurements come from FastAFD ([2611.07149](https://arxiv.org/abs/2611.07149), GB200 NVL72) and Step-3 ([2507.19427](https://arxiv.org/abs/2507.19427), H800).

| Measured on GPUs | Rows | Model | Mean error | Mean absolute error | Worst |
|---|---|---|---|---|---|
| Attention-FFN decode step, GB200 | 41 | roofline only | -18.5% | 18.5% | -37.3% |
| Attention-FFN decode step, GB200 | 41 | overheads fitted on the other model | +2.8% | 5.2% | -19.4% |
| Co-located vLLM throughput, GB200 | 30 | roofline only | +41.5% | 41.5% | +108.2% |
| Co-located vLLM throughput, GB200 | 30 | overheads fitted on the other model | +1.8% | 4.3% | +19.0% |
| Step-3 serving throughput, H800 | 3 | roofline only | +57.1% | 57.1% | +71.5% |
| Step-3 serving throughput, H800 | 3 | overheads fitted on GB200 | -2.9% | 3.3% | -6.3% |

A bare roofline flatters co-located serving about twice as much as attention-FFN serving. The fitted overheads remove most of that bias.

**How the overheads were fitted.** The GB200 rows cover two models, and each row is predicted with overheads fitted only on the other model. Ten variants of what to fit were compared on that same held-out error (`uv run afdsim calibrate --variants`, [calibration.json](../results/calibration.json)). The chosen one ties with two others within 0.2 points and follows the source paper's description of its expert kernel. The H800 rows are in no fit. Their layout splits experts across the 8 GPUs of a server, as Step-3 does, and was set that way after a first comparison with one expert group per GPU came out 49% low.

**Best configuration, measured and predicted**, with overheads fitted on the other model:

| Workload | Best attention-to-FFN ratio, measured / model | Best co-located width, measured / model | Attention-FFN speedup, measured / model |
|---|---|---|---|
| MiniMax-M2.5 4K | 9 / 11 | 32 / 16 | 1.005 / 1.137 |
| MiniMax-M2.5 8K | 15 / 17 | 32 / 32 | 1.024 / 1.084 |
| MiniMax-M2.5 16K | 17 / 17 | 32 / 64 | 1.022 / 1.038 |
| Qwen3-235B-A22B 4K | 5 / 3 | 16 / 16 | 1.063 / 0.996 |
| Qwen3-235B-A22B 8K | 7 / 5 | 16 / 16 | 1.098 / 1.033 |
| Qwen3-235B-A22B 16K | 11 / 9 | 32 / 32 | 1.171 / 1.043 |

The model puts attention-FFN ahead in five of the six cases where it was measured ahead, and calls the sixth a tie. The largest difference on a single speedup is 13 points.

**Against the papers' own arithmetic** the largest error is 3.0% over 53 rows from three papers. In the GB200 worked example of AFD-Ledger ([2608.04502](https://arxiv.org/abs/2608.04502)) both step times are within 4%, while the time of the expert stage alone is 13% low.

## Against AIConfigurator

AIConfigurator 0.12.0 is NVIDIA's planner. It interpolates kernels profiled on the target GPU, ships GB200 tables, and models attention-FFN serving, which makes it the strongest existing tool for this question. `scripts/compare_aiconfigurator.py` gives both tools the same published GB200 runs. Results are in [aiconfigurator.json](../results/aiconfigurator.json). afdsim is scored only on the rows AIConfigurator can predict, so the two columns always cover the same runs.

| Runs | AIConfigurator kernel tables | Rows it covers | AIConfigurator, mean error / mean absolute error | afdsim, same rows |
|---|---|---|---|---|
| Attention-FFN | vLLM 0.24 | 41 of 41 | -77.6% / 77.6% | -2.4% / 5.0% |
| Attention-FFN | vLLM 0.24, BF16 projections | 41 of 41 | -26.0% / 26.9% | -2.4% / 5.0% |
| Attention-FFN | TensorRT-LLM 1.3.0rc20 | 41 of 41 | -15.2% / 15.5% | -2.4% / 5.0% |
| Co-located | vLLM 0.24 | 18 of 30 | -60.2% / 60.2% | +0.6% / 4.2% |
| Co-located | vLLM 0.24, BF16 projections | 18 of 30 | -13.3% / 19.0% | +0.6% / 4.2% |
| Co-located | TensorRT-LLM 1.3.0rc20 | 6 of 30 | +5.3% / 5.7% | +3.2% / 4.9% |

- **What each tool was given.** afdsim's overheads come from the same paper as the runs, fitted on the other model. AIConfigurator's tables were collected independently of these runs, on the framework versions in the table. The co-located runs were measured on vLLM 0.31.0.
- **On 4-GPU co-located instances the two are level**, at 4.9% and 5.7%. At one attention node per expert node AIConfigurator predicts 2,369 tokens/s per GPU for MiniMax-M2.5 at 4K, against 2,341 measured.
- **The gap opens as the ratio grows.** At nine attention nodes per expert node AIConfigurator predicts 3,046 and afdsim 4,342, against 4,118 measured. The measured system uses an expert kernel that streams tokens through, and afdsim models that overlap.
- **The vLLM table for FP8 projections** adds about 41 ms per step for MiniMax-M2.5 at 4K, where the paper measured 3.8 ms for all kernels of that kind together ([details](upstream.md)).
- **Coverage.** The co-located rows are those for which AIConfigurator has all-to-all data.

## Which design the model picks

Predicted output tokens per second per GPU, at most 50 ms per output token and no resource above 90% busy:

| Model and pool | Prompt / output | Co-located | Prefill-decode | Attention-FFN |
|---|---|---|---|---|
| DeepSeek-V3, 64 H800 | 1024 / 256 | 1023 | **1109** | 740 |
| DeepSeek-V3, 64 H800 | 8192 / 1024 | 287 | **409** | 273 |
| Qwen3-235B, 72 GB200 | 1024 / 256 | 4499 | **5722** | **5722** |
| Qwen3-235B, 72 GB200 | 8192 / 1024 | 1712 | 1959 | **2081** |

The event simulator, given Poisson arrivals at each of these capacities, serves between 98% and 103% of the load in all twelve cases and stays inside both latency targets.

- **On 64 H800s the model picks prefill-decode.** DeepSeek-V3 needs 16 GPUs per instance. Attention-FFN uses 32 of the 64 GPUs for decode, which leaves two prefill instances against three for prefill-decode, and prefill sets the pace. At 128 GPUs the two are closer, 925 against 1109.
- **On GB200 attention-FFN and prefill-decode are within 6% of each other**, and co-located serving is 18% to 21% behind the best.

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

- **The pick changes to attention-FFN on oversubscribed, scattered racks** for DeepSeek-V3, with predicted leads of 13% at 2:1 and 11% at 4:1. Its micro-batches hide a slower exchange behind other work, and a co-located decode step has nothing to hide it behind. The event simulator serves the full predicted load in the 2:1 case ([results](../results/search-deepseek-v3-h800-scattered-2to1.json)).
- **Kimi K2 stays with prefill-decode** on every fabric. Its attention-FFN group takes 64 of the 128 GPUs, which leaves less for prefill.
- **Where the nodes sit matters more than the fabric.** The best placements fit inside one rack, so an oversubscribed spine costs nothing until the scheduler scatters their nodes.
- **Hashing alone costs 15%** on a scattered placement at 1:1. Spraying the same flows wins it back.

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

- **Link latency hardly matters.** Going from none to five times the value moves the split designs by 2% to 3% and co-located serving by 7% to 13%. The time spent around an exchange is far longer than the time on the wire: 71 us against 3 to 6 us.
- **The pick on H800 does not change** in any of the 16 changes.
- **On GB200 the pick depends on exchanges and expert kernels.** Attention-FFN leads in 4 of the 16 changes by at most 2%, and is 23% to 25% behind when exchanges, skew or expert kernels are twice as bad.

## Load and failure

`uv run afdsim stress` takes the best placement of each kind for DeepSeek-V3 on 128 H800s at 1024 / 256 ([results](../results/stress-deepseek-v3-h800.json)). Output lengths vary around their mean.

**Load.** All three serve what is offered up to the predicted capacity, with the 99th percentile of time to first token below 0.2 s.

| Offered, share of predicted capacity | Co-located: served / p99 time to first token | Prefill-decode | Attention-FFN |
|---|---|---|---|
| 100% | 100% / 0.15 s | 100% / 0.19 s | 100% / 0.19 s |
| 110% | 107% / 2.3 s | 110% / 0.45 s | 110% / 0.46 s |
| 125% | 107% / 14.8 s | 111% / 12.6 s | 111% / 12.7 s |

Past saturation throughput holds level, and the queue grows for as long as the overload lasts.

**Failure.** One instance is lost for 60 s at 70% load. The loss is seen at once and the instance serves again when the 60 s are over. Its KV cache is gone, so its requests move to another instance and recompute their prompt and all tokens so far.

| Kind | Lost | Tokens served during the outage | Requests restarted | First tokens later than 1 s | Longest pause |
|---|---|---|---|---|---|
| Co-located | 1 of 8 instances | 101% | 392 | 0.4% | 0.9 s |
| Prefill-decode | 1 of 6 prefill | 101% | 0 | 0% | 0.1 s |
| Prefill-decode | 1 of 2 decode | 86% | 1,736 | 3.3% | 8.8 s |
| Attention-FFN | 1 of 5 prefill | 100% | 0 | 0% | 0.1 s |
| Attention-FFN | 1 of 32 attention GPUs | 100% | 110 | 0% | 0.4 s |
| Attention-FFN | the expert GPUs | 0.4% | 0 | 0% | 60.1 s |

- **Attention-FFN has the smallest and the largest blast radius.** Losing an attention GPU is the mildest failure of all. Losing any of the 16 expert GPUs stops every response in the group until they are back.
- **Losing the expert GPUs costs no work.** Expert GPUs hold no request state, so nothing is recomputed.

## What was rejected

- **Packet-level network simulation.** The busiest-link time agrees with a max-min fair flow simulation within 1% and costs far less.
- **A fixed cost per exchange partner.** It needed 0.55 us for one model and 2.09 us for the other, so it was not a property of the network.
- **Fitting on co-located throughput alone.** Batches that fill the KV cache make attention time almost constant, so several sets of overheads fit equally well. One model's attention-FFN runs are needed as well.
- **Splitting experts across a node for attention-FFN only.** It would have favoured that design, so all three may do it.
- **An event per layer per micro-batch.** About 700 events per decode step for no change in the answer.
- **Headroom on split designs only.** The first rule kept prefill GPUs and KV links under 80% busy and left co-located instances without a margin. The load study showed that this alone decided the comparison, so one 90% rule covers every kind and every resource.
- **Pricing part of a prompt as a short prompt.** Attention costs more the further into a prompt a token is, so this made co-located serving look 60% faster at 8192 tokens. The search now charges a share of a whole prompt.
- **Counting every neighbour as sending at once.** It overstated spine traffic for co-located instances. Each instance now sees the traffic that the others really send.
