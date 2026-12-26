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
- **Its default vLLM setting is far off** because the table charges two small FP8 projections about 41 ms per step for MiniMax-M2.5 at 4K. The paper measured 3.8 ms for all kernels of that kind together.
- **It has no all-to-all data for experts spread over more than one node** for Qwen3-235B, and none for either model with TensorRT-LLM. For MiniMax-M2.5 on vLLM it falls back to 4-GPU data.
- **It covers far more than afdsim does**: dozens of models and GPUs, three serving frameworks, and deployment files.

## Which design wins

Predicted output tokens per second per GPU, at most 50 ms per output token:

| Model and pool | Prompt / output | Co-located | Prefill-decode | Attention-FFN |
|---|---|---|---|---|
| DeepSeek-V3, 64 H800 | 1024 / 256 | **1156** | 986 | 657 |
| DeepSeek-V3, 64 H800 | 8192 / 1024 | **511** | 363 | 242 |
| Qwen3-235B, 72 GB200 | 1024 / 256 | 4999 | **5595** | **5595** |
| Qwen3-235B, 72 GB200 | 8192 / 1024 | 1925 | 1884 | **2006** |

- **On H800, attention-FFN loses clearly.** DeepSeek-V3 needs 16 GPUs per instance, so 64 GPUs divide into few pieces, and prefill caps both split designs. At 128 GPUs attention-FFN reaches 979, level with prefill-decode (986) and still behind co-located (1156).
- **On GB200 the designs are within 12% of each other**, which is inside the error above. The model does not settle that case.

## What the network changes

`uv run afdsim network --gpus 128`, predicted tokens/s per GPU:

| Fabric between nodes | DeepSeek-V3, H800: co-located / prefill-decode / attention-FFN | Kimi K2, H100: co-located / prefill-decode / attention-FFN |
|---|---|---|
| Rail-optimised, 1:1 | **1156** / 986 / 979 | **760** / 704 / 469 |
| Racks, packed, 4:1 | **1156** / 986 / 979 | **760** / 704 / 469 |
| Racks, scattered, 1:1, sprayed | **1152** / 985 / 979 | **756** / 703 / 469 |
| Racks, scattered, 1:1, hashed | **955** / 875 / 871 | **684** / 667 / 467 |
| Racks, scattered, 2:1, hashed | **811** / 786 / 780 | 493 / **508** / 371 |
| Racks, scattered, 4:1, hashed | 678 / **705** / 684 | 336 / **363** / 259 |

- **Where the nodes sit matters more than the fabric.** The best placements fit inside one rack, so an oversubscribed spine costs nothing until the scheduler scatters their nodes.
- **Hashing alone costs 17%** on a scattered placement at 1:1. Spraying the same flows wins it back.
- **The lead moves from co-located to prefill-decode** on scattered, oversubscribed racks. The gaps there are 3% to 8%, within the model's error, so this is a direction and not a verdict.
- **No fabric made attention-FFN the winner** in these cases.

An earlier version counted every co-located instance as sending at the same moment and ignored prefill traffic next to decode. That made the split designs look 23% to 43% better on scattered racks. Each instance now sees the traffic its neighbours really send.

## What was rejected

- **Packet-level network simulation.** The busiest-link time agrees with a max-min fair flow simulation within 1% and costs far less. It leaves out effects inside a switch.
- **A fixed cost per exchange partner.** It needed 0.55 us for one model and 2.09 us for the other, so it was not a property of the network.
- **Fitting on co-located throughput alone.** Batches that fill the KV cache make attention time almost constant, so several sets of overheads fit equally well. One model's attention-FFN runs are needed as well.
- **Splitting experts across a node for attention-FFN only.** It would have favoured that design, so all three may do it.
- **An event per layer per micro-batch.** About 700 events per decode step for no change in the answer.

## Limits

- **Close calls are not settled.** See the 13-point error on a single speedup.
- **Calibrated on two models and one GPU generation.** The H800 check is three rows. No paper used here publishes co-located H800 throughput, so the co-located lead on H800 has no measurement behind it.
- **Some link latencies are borrowed.** They are measured for H800 NVLink, NDR InfiniBand and 400G Ethernet ([2505.09343](https://arxiv.org/abs/2505.09343)). Other generations reuse those values, and PCIe is assumed.
- **Work is spread evenly over the GPUs of an instance.** One long prompt on one GPU is not modelled.
- **The search leaves headroom only on split designs.** Prefill GPUs and KV links are held to 80% busy, while co-located instances have no such cap.
- **Prefill always runs co-located**, and speculative decoding is left out.
