# attention-ffn-disaggregation-simulator

A cost model and discrete-event simulator that answers one question: when does it pay to run the attention and feed-forward layers of a large language model on different GPUs, once the network between them is counted?

It compares three ways to serve a model on the same GPUs:

- **Co-located**: every instance runs whole layers, and prefill and decode share it.
- **Prefill-decode**: separate prefill and decode instances, with each request's KV cache sent across once.
- **Attention-FFN**: a prefill pool, attention GPUs that hold the KV cache, and expert GPUs that exchange activations with them at every layer.

You give it a model shape, a GPU pool with its links, a request stream and latency targets. It returns throughput, time to first token, inter-token latency, link utilisation and the best placement it finds. It runs on a laptop.

## Quickstart

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/Esoteriikos/attention-ffn-disaggregation-simulator
cd attention-ffn-disaggregation-simulator
uv run afdsim demo
```

This sends 200 requests through all three deployments of DeepSeek-V3 on 64 H800 GPUs and prints:

```
deployment     | gpus | out tok/s | tok/s/gpu | ttft p50 ms | ttft p99 ms | itl mean ms | itl p99 ms | link utilisation
---------------+------+-----------+-----------+-------------+-------------+-------------+------------+----------------------------------------
colocated      | 64   | 1620      | 25.3      | 49.1        | 118.5       | 16.60       | 42.08      | -
prefill-decode | 64   | 1607      | 25.1      | 44.7        | 234.6       | 16.76       | 18.96      | kv-transfer 0%
attention-ffn  | 64   | 1345      | 21.0      | 44.7        | 234.6       | 32.94       | 38.13      | kv-transfer 0%, dispatch 3%, combine 5%
```

The demo runs at light load, so the latency columns are the ones to compare.

| Command | What it does |
|---|---|
| `uv run afdsim search --simulate` | Ranks placements for a latency target, then runs the best of each kind through the event simulator |
| `uv run afdsim simulate --deployment afd:prefill_gpus=16,attention=32,ffn=16` | Runs a deployment you describe |
| `uv run afdsim simulate --deployment afd:prefill_gpus=16,attention=32,ffn=16 --fail ffn:0@5+10` | The same, losing the expert GPUs at 5 s for 10 s |
| `uv run afdsim stress` | Sweeps the load and loses one instance of each role |
| `uv run afdsim sensitivity` | Changes each assumption and searches again |
| `uv run afdsim network` | Finds the best placement on seven network fabrics |
| `uv run afdsim cost --batch 256 --context 8192` | Shows time and bytes for one layer |
| `uv run afdsim validate --verbose` | Compares the model with published numbers |
| `uv run afdsim calibrate --variants` | Fits the overheads and scores each variant on runs it was not fitted to |
| `uv run afdsim models`, `uv run afdsim hardware --sources` | Lists presets and where their numbers come from |

`--model` and `--hardware` take a preset name or a path to your own YAML file.

## Results

### It reproduces the published arithmetic

`uv run afdsim validate` recomputes figures that three papers derive by hand and compares them, writing [results/validation.json](results/validation.json).

| Figure | Rows | Mean error | Largest error |
|---|---|---|---|
| Step-3 bytes and FLOPs per token ([2507.19427](https://arxiv.org/abs/2507.19427)) | 24 | 0.0% | 0.3% |
| Step-3 dollars per token | 24 | -0.1% | 3.0% |
| Best attention-to-FFN ratio ([2601.21351](https://arxiv.org/abs/2601.21351)) | 3 | -0.2% | 0.7% |
| Link-bound FFN utilisation ([2602.09721](https://arxiv.org/abs/2602.09721)) | 2 | +0.1% | 0.1% |

The same command compares the model with 74 throughput and step-time measurements published for GB200 and H800 GPUs. The [write-up](docs/writeup.md#against-gpu-measurements) has that validation in full.

### It tracks published attention-FFN runs more closely than AIConfigurator

[AIConfigurator](https://github.com/ai-dynamo/aiconfigurator) 0.12.0 is NVIDIA's planner. It predicts from kernels profiled on the GPU and also models attention-FFN serving. Both tools were given the batch, context and layout of the same published GB200 NVL72 runs of Qwen3-235B and MiniMax-M2.5 ([2611.07149](https://arxiv.org/abs/2611.07149)), 4K to 16K prompts.

| Published runs | Rows | afdsim, mean absolute error | AIConfigurator, mean absolute error |
|---|---|---|---|
| Attention-FFN decode throughput | 41 | 5.0% | 15.5% |
| Co-located vLLM throughput, 4 GPUs per instance | 6 | 4.9% | 5.7% |

afdsim uses overheads fitted on the other model's runs from the same paper. AIConfigurator uses its TensorRT-LLM kernel tables, its closest setting. The command is `uv run --python 3.12 --with aiconfigurator==0.12.0 python scripts/compare_aiconfigurator.py` on Linux, run here on a GitHub Actions `ubuntu-latest` machine. Every row and setting is in [results/aiconfigurator.json](results/aiconfigurator.json).

### It searches thousands of placements in seconds

The search tries every split of the GPU budget, tensor-parallel width, expert-parallel width and micro-batch count that fits in memory. These are the model's best placements at no more than 50 ms per output token, with every resource kept at or below 90% busy.

| Model and pool | Prompt / output | Placements tried | Best placement | Predicted tokens/s per GPU | Command |
|---|---|---|---|---|---|
| Qwen3-235B, 72 GB200 | 8192 / 1024 | 4,189 | Attention-FFN: 34 prefill, 30 attention, 8 expert GPUs | 2,081 | `uv run afdsim search --simulate --model qwen3-235b-a22b --hardware gb200-nvl72 --prompt 8192 --output 1024 --ttft 5000` |
| Qwen3-235B, 72 GB200 | 1024 / 256 | 4,189 | Prefill-decode and attention-FFN, level | 5,722 | `uv run afdsim search --simulate --model qwen3-235b-a22b --hardware gb200-nvl72` |
| DeepSeek-V3, 64 H800 | 1024 / 256 | 328 | Prefill-decode: 48 prefill, 16 decode GPUs | 1,109 | `uv run afdsim search --simulate` |
| DeepSeek-V3, 64 H800 | 8192 / 1024 | 328 | Prefill-decode: 48 prefill, 16 decode GPUs | 409 | `uv run afdsim search --simulate --prompt 8192 --output 1024 --ttft 5000` |

A 4,189-placement search takes about 3 seconds on a Windows 11 laptop. The best placement of every kind is in [results/](results/) as `search-*.json`.

### Its two layers agree

The search uses closed-form estimates, and the event simulator plays out individual requests. With Poisson arrivals at the full predicted capacity, the event simulator serves the offered load within 3% and keeps the 99th percentile of time to first token inside its target. That holds for all three kinds of deployment in all four rows above, from the same commands.

### It shows when the network decides

`uv run afdsim network --gpus 128` repeats the search for DeepSeek-V3 on 128 H800s, 1024 / 256, on seven fabrics. The best design changes with the fabric:

| Fabric between nodes | Best placement | Predicted tokens/s per GPU |
|---|---|---|
| Rail-optimised, 1:1 | Prefill-decode | 1,109 |
| Racks of 4 nodes, 4:1 oversubscribed, instances kept inside a rack | Prefill-decode | 1,109 |
| Racks of 4 nodes, 1:1, scattered nodes, flows sprayed | Prefill-decode | 1,108 |
| Racks of 4 nodes, 1:1, scattered nodes, flows hashed | Prefill-decode | 945 |
| Racks of 4 nodes, 2:1 oversubscribed, scattered nodes, flows hashed | Attention-FFN, 13% ahead of prefill-decode | 870 |
| Racks of 4 nodes, 4:1 oversubscribed, scattered nodes, flows hashed | Attention-FFN, 11% ahead of prefill-decode | 759 |

All seven fabrics are in [results/network-deepseek-v3-h800.json](results/network-deepseek-v3-h800.json), with Kimi K2 on 128 H100s beside it.

### It finds the breaking point and the blast radius

`uv run afdsim stress` runs the best placements for DeepSeek-V3 on 128 H800s, 1024 / 256. Under rising load, throughput follows the offered load up to the predicted capacity and then levels off 7% to 11% above it, for all three kinds. Every request completes, up to 125% load.

It then takes one instance away for 60 seconds at 70% load. Every request still completes and each token is sent exactly once. What the user notices depends on what was lost:

| Lost for 60 s | Requests restarted | Longest pause in a response |
|---|---|---|
| One attention GPU of 32 (attention-FFN) | 110 | 0.4 s |
| One co-located instance of 8 | 392 | 0.9 s |
| One decode instance of 2 (prefill-decode) | 1,736 | 8.8 s |
| The expert GPUs (attention-FFN) | 0 | 60.1 s |

Full numbers are in [results/stress-deepseek-v3-h800.json](results/stress-deepseek-v3-h800.json).

### Its H800 answer holds when the assumptions move

`uv run afdsim sensitivity` changes seven assumptions one at a time, 16 changes in all: link latency from zero to five times its value, and overheads and expert skew from half to double. For DeepSeek-V3 on 64 H800s, 1024 / 256, prefill-decode stays the best design in all 16 ([results/sensitivity-deepseek-v3-h800.json](results/sensitivity-deepseek-v3-h800.json)).

Results use Python 3.13 on Windows 11 with the locked dependencies.

### On a GPU cluster

Three scripts measure the same quantities on real hardware with NCCL, PyTorch and vLLM, and set each measurement beside the prediction. The [GPU runbook](docs/gpu-runbook.md) has the setup, the hardware and the run times.

| Row | Quantity | Command | Hardware, commit | Measured | Predicted |
|---|---|---|---|---|---|
| 1 | Link latency and bandwidth, expert exchange time | `torchrun --nnodes 2 --nproc-per-node 8 ... scripts/gpu/exchange.py` | | | |
| 2 | Decode step, attention-FFN over co-located | `torchrun --nnodes 2 --nproc-per-node 8 ... scripts/gpu/decode_step.py` | | | |
| 3 | vLLM capacity, prefill-decode over co-located | `python scripts/gpu/serving.py --proxy ...` | | | |

## Design

**The hard part is the network.** Attention-FFN disaggregation gathers tokens from many attention GPUs so that each expert has enough work, and pays for it with a round trip at every layer. The model follows what crosses each boundary:

- **Activations.** A token goes to each expert GPU that holds one of its experts, and a partial sum comes back from each.
- **Routes.** Each flow is routed over NVLink, network cards and spine uplinks for the GPUs it really runs between, on rail-optimised or top-of-rack fabrics, with oversubscription and with hashed or sprayed flows. The busiest link sets the time. A test checks this against a max-min fair flow simulation, and the two agree within 1%.
- **Neighbours.** Every instance sees the spine traffic that the others send at the same time, and the network-card time that KV transfers take.
- **KV cache.** A request lives on one tensor-parallel group, so only that group's network cards can send it. Transfers queue at both ends and count towards routing while in flight.
- **Uneven experts.** The busiest expert GPU sets the pace, so its expected load is computed from the expert popularity spread and the tokens in the batch.
- **Failures.** An instance that fails loses its KV cache, so its requests move and recompute everything they had. Expert GPUs hold no request state, so losing them stalls the group and loses nothing.
- **Overlap.** Micro-batches keep attention, network and experts busy at once. A layer takes as long as its busiest stage, or one trip round the loop if that is longer. A test checks this against an event-by-event pipeline.

Compute and memory time follow a roofline plus fitted overheads for kernel launches, exchanges and expert skew. The overheads are fitted on one model's published runs and scored on another's.

**Rejected:**

- *Packet-level network simulation.* The busiest-link form gives the same transfer times as fair sharing at a small fraction of the cost, which is what makes searching thousands of placements possible.
- *A fixed cost per exchange partner.* The two models it was fitted to needed values almost four times apart, so it was not a property of the network. Expert skew explains the same runs.
- *An event per layer per micro-batch.* Activation traffic is added to each step in closed form, and only KV transfers are events.

The [write-up](docs/writeup.md) covers the full design, the choices tried and the complete comparison. [docs/upstream.md](docs/upstream.md) describes a finding for AIConfigurator.

## Licence

MIT, see [LICENSE](LICENSE). Published measurements are cited to their papers in the preset files.
