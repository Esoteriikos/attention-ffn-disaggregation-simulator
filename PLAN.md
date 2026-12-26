# Plan: attention-ffn-disaggregation-simulator

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

## Status

Level 2. The package, the calibration against published runs and the placement
search are merged. Still open:

- README.md still shows the level 1 numbers. Its tables must be rewritten from
  the current files in `results/`.
- Level 3: the network model (`network.py`) is written and checked against a
  max-min fair flow simulator. On the fabrics tried it changes where to place
  instances, not reliably which kind of deployment wins. Write this up.
- Level 4: sensitivity to link latencies, load tests, `docs/writeup.md`, and
  `docs/gpu-runbook.md` with the script for the cluster measurement.

Decisions since level 1:

- 2026-12-26: Overheads are fitted to one model's GB200 runs and judged on the
  other's. Variants were compared on that held-out error (`afdsim calibrate
  --variants`). The chosen one ties with two others within 0.2 points and was
  picked because the source paper describes a streaming expert kernel. The
  held-out rows had been looked at by then.
- 2026-12-26: Step-3's H800 rows are in no fit, but the expert layout used for
  them was corrected after seeing a first error, so they are not a blind test.
- 2026-12-26: Experts may be split over the GPUs of a node in every kind of
  deployment, not only attention-FFN, to keep the comparison fair.
- 2026-12-26: Instances see the spine traffic their neighbours really send.
  Counting all co-located instances as sending at once, and ignoring prefill
  traffic next to decode, had made the split designs look 23% to 43% better.
- 2026-12-26: Link latencies are DeepSeek's measurements (arXiv:2505.09343v2,
  Table 5). Other link generations borrow them.

## The question

When does splitting the attention and feed-forward (FFN) parts of a transformer
layer across different GPUs pay off, once real network costs are counted?

Attention during decode is memory-bound: every step reads the whole KV cache for
every request in the batch and does little arithmetic per byte. The FFN, in a
mixture-of-experts (MoE) model, is compute-bound only when each expert sees enough
tokens; a small per-GPU batch leaves the expert GEMMs starved. Attention-FFN
disaggregation (AFD) puts attention on one GPU pool and experts on another so that
many attention GPUs can feed one FFN pool, raising the tokens per expert without
raising the KV cache per GPU. The price is a round trip over the network for every
layer of every step: dispatch activations to the FFN pool, run the experts, send
the result back. Whether the price is worth paying depends on the model's shape,
the GPU's compute-to-bandwidth ratio, the link, and the batch and context.

## Baselines

1. **Co-located** serving: each instance runs full layers on its own GPUs, with
   tensor parallelism for attention and expert parallelism for the MoE inside the
   instance; prefill and decode share the instance (continuous batching with
   chunked prefill). This is what vLLM and TensorRT-LLM do by default.
2. **Prefill-decode (PD) disaggregation**: prefill instances build the KV cache and
   ship it once per request to a decode instance over the inter-node link. Decode
   instances are co-located layers otherwise.
3. **Attention-FFN disaggregation**: a PD split for prefill, and a decode group
   made of `n_a` attention instances and `n_f` FFN instances that exchange
   activations every layer, pipelined over `m` micro-batches (the ping-pong
   schedule of MegaScale-Infer and Step-3).

## The hard problem

Modelling the network honestly. The gain of AFD is a batching gain on the FFN side;
the loss is transfer time that cannot be hidden when it exceeds the compute of a
stage. Getting the answer right means getting these right:

- **What crosses the boundary.** Per layer and micro-batch: `tokens × hidden ×
  bytes` dispatched, replicated to every FFN GPU that holds one of the token's
  top-k experts, and the same back for the combine. Dispatch is 1 byte per element
  (FP8) and combine 2 bytes (BF16) in Step-3 and the Baidu analysis; the
  simulator makes both configurable. For PD, the whole KV cache of a request:
  `prompt × layers × kv_bytes_per_token_per_layer`, which depends on the attention
  type (GQA, MLA, MFA) and KV dtype.
- **Bandwidth and latency per link type.** NVLink, PCIe, InfiniBand and Ethernet
  differ by 30× in bandwidth and by an order of magnitude in per-message latency.
  Transfer time is `latency + bytes / (bandwidth × efficiency)`. Small per-layer
  messages at low batch are latency-bound, which is why AFD on an InfiniBand
  cluster needs a few milliseconds per layer and on NVL72 a few hundred
  microseconds.
- **Contention.** Links are shared. In the discrete-event simulator every link is a
  resource; KV transfers and activation traffic queue on it, and utilisation is
  reported. In the analytical evaluator the FFN side's ingress bandwidth is the
  sum over its GPUs, the attention side's egress is per attention node, and the
  transfer time is the larger of the two (MegaScale-Infer, Eq. 6).
- **Overlap.** With `m` micro-batches the per-layer round takes
  `max(m × max(t_a, t_f, t_c), t_a + t_f + 2 t_c)`: either the busiest stage or the
  loop latency bounds it. The analytical form is checked against an event-level
  pipeline in tests.

Choices rejected:

- Packet-level network simulation (as in AstraSim). Too slow for request streams
  of thousands of requests and not needed to answer the question at this level.
  The link-as-resource model captures serialisation and queueing, not head-of-line
  effects inside a switch.
- Fitting per-kernel constants from measurements (as MegaScale-Infer and FastAFD
  do). There is no GPU here to measure on. The cost model is roofline with
  stated efficiency factors, and the validation section reports the error that
  this costs.

## Cost model

Per layer, for `n` tokens with contexts `c_i`:

- Attention FLOPs: `2 × n × attention_params` for projections plus
  `4 × heads × head_dim × Σ c_i` for the attention core (halved for causal
  prefill). For MLA the core uses the absorbed latent width `kv_lora + rope`.
- Attention bytes: attention weights once per iteration, plus
  `Σ c_i × kv_bytes_per_token` in decode. A prefill chunk reads the prefix
  before it once, not once per token.
- FFN FLOPs: `2 × n × 3 × hidden × inter × active_experts`. FFN bytes: weights
  of every expert that at least one token hits, expected under uniform routing.
- Time per part: `max(flops / (peak × mfu), bytes / (bw × eff))`.

## Validation targets (from the cited papers)

Where the paper gives all inputs, the simulator must reproduce the output:

1. Step-3, Tables 2, 3 and 6: per-token KV bytes, attention FLOPs, linear FLOPs
   and FFN FLOPs at 8K and 32K context for DeepSeek-V3, Qwen3-235B-A22B and
   Step-3, and the cost per million tokens on H800 and H20.
2. Theoretically Optimal A/F Ratios (v1), Sec. 5.4: optimal attention-to-FFN
   ratio r* = 7.08, 9.34, 10.31 at batch 128, 256, 512 from the paper's fitted
   stage coefficients.
3. AFD-Ledger, Sec. 2.1: the worked GB200 NVL72 example for Qwen3-235B at 8K
   context (attention HBM time, dispatch time, TPOT for co-located EP=4 and for
   AFD 28+4, and the 1.404× ratio against FastAFD's measured 1.414×).
4. Revealing the Challenges (Baidu), Eq. 19: AFD FFN utilisation ceiling of 33.1%
   on H800 and 65.5% on GB200 for an expert intermediate size of 2048.
5. FastAFD, Table 1: measured speedup of AFD over wide expert parallelism on
   GB200 NVL72 at 4K, 8K and 16K prompts, for Qwen3-235B and MiniMax-M2.5. The
   appendix also gives step times and batch sizes (Tables A8, A9) and vLLM
   throughput by expert-parallel width (Tables A3, A4), which are used directly.
6. Step-3, Table 8: measured tokens/s per GPU on H800.

### What the comparison showed

The formulas reproduce the papers' arithmetic, but the model is optimistic
against real GPUs, and unevenly so: AFD decode steps come out about 18% short
and co-located throughput about 40% high. It therefore predicts a tie on GB200
(0.97 to 1.01) where AFD was measured ahead by 0.5% to 17%. FastAFD
measured 3.5 to 7.5 ms per step of auxiliary attention-side kernels (projections,
normalisation, routing), most of which a roofline leaves out. That is the first
thing to add at level 2.

The GB200 worked example matches within 4% on step time partly by luck: its
communication term is 33% high because of the assumed 5 us link latency, while
the bytes are lower than the paper's. Its 0.438 ms works out to 16 bytes per
token and hidden element, which fits one BF16 copy per expert; this model sends
one copy per destination GPU.

## Done criteria for level 1

- `uv run afdsim demo` runs a request stream under the three deployments on one
  model and hardware preset and prints throughput, TTFT, ITL and link utilisation.
- `uv run afdsim search` enumerates placements for a model on a hardware pool and
  reports the best for a latency target.
- `uv run afdsim validate` writes `results/validation.json` with predicted and
  published values and the relative error for the targets above.
- Tests on toy configs with hand-computed expectations pass in CI.
- README in STANDARDS layout, with the error against published measurements.

## Levels

1. **Works**: the above. Analytical roofline, link-as-resource network, Poisson
   stream, three deployments, placement search, paper reproduction.
2. **Measured**: compare the placement search against a published planner (Vidur,
   or the AIConfigurator database used in arXiv:2605.28302) on the same inputs;
   numbers in README.
3. **Hard part**: a network model with contention and topology (rail-optimised
   fabric, oversubscription), checked against a packet-level reference on small
   cases, with tests showing where the simple model is wrong.
4. **Proven**: a real-cluster measurement from a rented node pair, limits stated,
   write-up.

## Papers used

- MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert
  Parallelism. arXiv:2504.02263. Performance model (Sec. 4), ping-pong
  pipeline conditions, M2N traffic, Mixtral/DBRX configs.
- Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective
  Decoding. arXiv:2507.19427. Decoding cost tables, the 3H bytes per token
  transfer rule, the 50 ms TPOT budget split into three 16.6 ms stages, measured
  tokens/s per GPU on H800.
- Theoretically Optimal Attention/FFN Ratios in Disaggregated LLM Serving.
  arXiv:2601.21351 (v1, Jan 2026). Three bottleneck regimes and the closed-form
  optimal ratio.
- Revealing the Challenges of Attention-FFN Disaggregation for Modern MoE Models
  and Hardware Systems. arXiv:2602.09721 (Feb 2026). Extended roofline, the
  dead zone where more FFN instances do not help, the scale-up/scale-out
  bandwidth ratio test, Tables 4 and 5.
- How Far Can Disaggregation Go? A Design-Space Exploration of Attention-FFN
  Disaggregation for Efficient MoE LLM Serving. arXiv:2605.28302 (May 2026).
  Pipeline latency form with M micro-batches, the finding that AFD wins latency
  and loses throughput panels, NVLink 450 vs InfiniBand 25 GB/s placement effect.
- AFD-Ledger: Deployment Provisioning for Attention-FFN Disaggregation.
  arXiv:2608.04502 (Aug 2026). Provisioning as a search over both families, the
  worked GB200 example, the 0.71× result against the best co-located plan.
- When Does Disaggregation Pay? Simulating Prefill-Decode-Attention-FFN
  Specialization for Agentic LLM Inference. arXiv:2608.03741 (Aug 2026).
  Discrete-event simulator with roofline stages; disaggregation pays when the
  workload is prefill-heavy.
- FastAFD: When Does Attention-FFN Disaggregation Pay on Rack-Scale NVLink?
  arXiv:2611.07149 (Nov 2026). Speedup = batch gain × overlap gain ×
  disaggregation cost r/(r+1); measured Table 1 on GB200 NVL72.
- AFORE: Attention-FFN Disaggregation with Overlapped Reconfiguration of Experts.
  arXiv:2610.03203 (Oct 2026). Abstract only. It targets expert load imbalance,
  which level 1 does not model.

## Decisions

- 2026-12-25: AFD is decode-only, with a separate prefill pool, as in Step-3 and
  MegaScale-Infer. Prefill in AFD form is left for later.
- 2026-12-25: Routing is uniform over experts. Imbalance is a level 3 topic.
- 2026-12-25: Per-layer AFD traffic is accounted analytically on the link
  (busy time added per step); KV transfers are simulated as queued events. An
  event per layer per micro-batch would be ~700 events per decode step and too
  slow in Python for streams of thousands of requests.
- 2026-12-26: The search and the event simulator must agree. Confirming search
  winners in the simulator exposed four prefill cost errors and three KV
  transfer errors, so `search --simulate` stays as a standing check.
- 2026-12-26: Both disaggregated families get the same range of prefill sizes.
  An earlier limit of four prefill instances for AFD alone biased the search.
- 2026-12-26: Nothing is fitted to the measured rows. Tests bound the known
  error so that a change that makes it worse fails.
- 2026-12-26: Every link latency is an assumption, marked in the preset file.
- 2026-12-25: Package name `afdsim`, CLI `afdsim`. Dependencies: simpy, numpy,
  pyyaml. No GPU, no Rust on this machine; pure Python.
