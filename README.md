# attention-ffn-disaggregation-simulator

A cost model and discrete-event simulator that asks when it pays to run the attention and feed-forward layers of a large language model on different GPUs, once the network between them is counted.

It compares three ways to serve a model on the same GPUs:

- **Co-located**: every instance runs whole layers, and prefill and decode share it.
- **Prefill-decode**: separate prefill and decode instances, with each request's KV cache sent across once.
- **Attention-FFN**: a prefill pool, attention GPUs that hold the KV cache, and expert GPUs that exchange activations with them at every layer.

Inputs are a model shape, a GPU pool with its links, a request stream and latency targets. Outputs are throughput, time to first token, inter-token latency, link utilisation and the best placement found.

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
colocated      | 64   | 1779      | 27.8      | 32.6        | 76.8        | 8.12        | 24.89      | -
prefill-decode | 64   | 1770      | 27.7      | 30.3        | 137.5       | 8.46        | 10.27      | kv-transfer 0%
attention-ffn  | 64   | 1666      | 26.0      | 30.3        | 137.5       | 14.21       | 18.17      | kv-transfer 0%, dispatch 7%, combine 8%
```

The demo runs at light load, so throughput follows the arrival rate and the latency columns are the ones to compare.

| Command | What it does |
|---|---|
| `uv run afdsim search --simulate` | Ranks placements for a latency target, then runs the best of each kind through the event simulator |
| `uv run afdsim simulate --deployment afd:prefill_gpus=16,attention=32,ffn=16` | Runs a deployment you describe |
| `uv run afdsim cost --batch 256 --context 8192` | Shows time and bytes for one layer |
| `uv run afdsim validate --verbose` | Compares the model with published numbers |
| `uv run afdsim models`, `uv run afdsim hardware --sources` | Lists presets and where their numbers come from |

`--model` and `--hardware` take a preset name or a path to your own YAML file.

## Results

### Against published numbers

`uv run afdsim validate` writes [results/validation.json](results/validation.json). No constant is fitted to these rows. A positive error means the model's number is higher.

| Compared with | Kind | Rows | Mean error | Worst error |
|---|---|---|---|---|
| Step-3 bytes and FLOPs per token ([2507.19427](https://arxiv.org/abs/2507.19427)) | paper's arithmetic | 24 | 0.0% | +0.3% |
| Step-3 dollars per token | paper's arithmetic | 24 | -0.1% | -3.0% |
| Best attention-to-FFN ratio ([2601.21351](https://arxiv.org/abs/2601.21351)) | paper's arithmetic | 3 | -0.2% | -0.7% |
| Link-bound FFN utilisation ([2602.09721](https://arxiv.org/abs/2602.09721)) | paper's arithmetic | 2 | +0.1% | +0.1% |
| GB200 worked example ([2608.04502](https://arxiv.org/abs/2608.04502)) | paper's arithmetic | 8 | +3.4% | +32.8% |
| Attention-FFN decode step, GB200 NVL72 ([2611.07149](https://arxiv.org/abs/2611.07149)) | measured on GPUs | 41 | -18.5% | -37.3% |
| Co-located vLLM throughput, GB200 NVL72 (same paper) | measured on GPUs | 30 | +40.2% | +106.1% |
| Step-3 serving throughput, H800 | measured on GPUs | 3 | +47.3% | +54.7% |

The formulas match. Real GPUs are slower than the formulas, and co-located serving is flattered more than attention-FFN serving. That changes the answer on GB200:

| Workload | Best ratio, measured / model | Best co-located width, measured / model | Attention-FFN speedup, measured / model |
|---|---|---|---|
| MiniMax-M2.5 4K | 9 / 11 | 32 / 64 | 1.005 / 0.981 |
| MiniMax-M2.5 8K | 15 / 17 | 32 / 64 | 1.024 / 0.986 |
| MiniMax-M2.5 16K | 17 / 17 | 32 / 64 | 1.022 / 0.976 |
| Qwen3-235B-A22B 4K | 5 / 7 | 16 / 32 | 1.063 / 1.008 |
| Qwen3-235B-A22B 8K | 7 / 9 | 16 / 64 | 1.098 / 0.974 |
| Qwen3-235B-A22B 16K | 11 / 17 | 32 / 64 | 1.171 / 0.979 |

The model calls every case close to a tie. The measurements put attention-FFN ahead by 0.5% to 17%.

### Best placement found

These are the model's predictions, in output tokens per second per GPU, with at most 50 ms per output token. Read them with the errors above in mind.

| Model and pool | Prompt / output | Co-located | Prefill-decode | Attention-FFN | Command |
|---|---|---|---|---|---|
| DeepSeek-V3, 64 H800 | 1024 / 256 | 659 | 579 | 386 | `uv run afdsim search --simulate` |
| DeepSeek-V3, 64 H800 | 8192 / 1024 | 323 | 239 | 160 | `uv run afdsim search --prompt 8192 --output 1024 --ttft 5000` |
| Qwen3-235B, 72 GB200 | 1024 / 256 | 11990 | 8653 | 8869 | `uv run afdsim search --model qwen3-235b-a22b --hardware gb200-nvl72` |
| Qwen3-235B, 72 GB200 | 8192 / 1024 | 3781 | 2783 | 2783 | `uv run afdsim search --model qwen3-235b-a22b --hardware gb200-nvl72 --prompt 8192 --output 1024 --ttft 5000` |

Full output is in `results/search-*.json`. On H800, co-located leads attention-FFN by 1.7 to 2 times. That is more than the bias seen on GB200, but none of the papers used here has a co-located H800 run to check it against. DeepSeek-V3 needs at least 16 H800s per instance, which leaves few ways to divide 64 GPUs, and prefill is what caps both split designs. On GB200 the gap to co-located is about 1.35 times, which is within the model's error.

At 80% of predicted capacity on the first row, the event simulator serves within 2% of the offered load for all three deployments.

Results were produced at commit `7e4e7eb` with Python 3.13 on Windows 11, using the locked dependencies.

## Design

**The hard part is the network.** Attention-FFN disaggregation gathers tokens from many attention GPUs so that each expert has enough work, and pays for it with a round trip at every layer. The model follows what crosses each boundary:

- **Activations.** A token goes to each expert GPU that holds one of its experts, and a partial sum comes back from each. The slower side of the link sets the time.
- **KV cache.** A request lives on one tensor-parallel group, so only that group's network cards can send it. Transfers queue at both ends and count towards routing while in flight.
- **Link choice.** A deployment that fits in one NVLink domain stays on NVLink. Anything larger uses the slower link between nodes.
- **Overlap.** Micro-batches keep attention, network and experts busy at once. A layer takes as long as its busiest stage, or one trip round the loop if that is longer. A test checks this against an event-by-event pipeline.

Compute and memory time follow a roofline: whichever of arithmetic or memory traffic takes longer. The search uses closed-form estimates, and the event simulator then checks its winners under Poisson arrivals.

**Rejected:**

- *Packet-level network simulation.* Too slow for thousands of requests. Links are queued resources instead, which captures waiting but not effects inside a switch.
- *Constants fitted to measurements.* They would hide the error reported above.
- *An event per layer per micro-batch.* Activation traffic is added to each step in closed form, and only KV transfers are events.

[PLAN.md](PLAN.md) has the full design, the papers used and the decisions made.

## Limits

- **Close calls are not reliable.** Treat a difference under about 40% between deployments as undecided.
- **Small kernels are missing.** Normalisation, routing and kernel launches are left out. FastAFD measured several milliseconds per step for this kind of work, which is about the size of the gap in step time.
- **Link latencies are assumptions.** Vendor pages do not state an end-to-end figure. In the GB200 worked example communication comes out 33% too slow, and most of that time is assumed latency.
- **Experts are chosen uniformly.** Real routing is uneven, and the busiest expert GPU sets the pace.
- **Work is spread evenly over the GPUs of an instance.** One long prompt on one GPU is not modelled.
- **The search leaves headroom only on split designs.** Prefill GPUs and KV links are held to 80% busy, while co-located instances have no such cap.
- **Prefill always runs co-located**, and speculative decoding is left out.
