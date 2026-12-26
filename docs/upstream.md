# For AIConfigurator: the GB200 vLLM table for FP8 projections has a 0.3 ms floor

Found while comparing against AIConfigurator 0.12.0 (`scripts/compare_aiconfigurator.py`), and checked in the raw table at commit `6cd6f96` of [ai-dynamo/aiconfigurator](https://github.com/ai-dynamo/aiconfigurator). Not sent yet.

## What is wrong

In `aic-core/src/aiconfigurator_core/systems/data/gb200/gemm/vllm/0.24.0/gemm_perf.parquet`, the `fp8_block` rows never go below about 0.28 ms, however small the matrix is. Every other precision in that table, and `fp8_block` in the TensorRT-LLM table, takes about 0.01 ms for small ones. Latency in ms for `n = k = 4096`:

| m | vLLM `fp8_block` | vLLM `bfloat16` | vLLM `fp8` | TensorRT-LLM `fp8_block` |
|---|---|---|---|---|
| 1 | 0.791 | 0.010 | 0.027 | 0.009 |
| 128 | 0.315 | 0.009 | 0.011 | 0.011 |
| 1024 | 0.275 | 0.022 | 0.026 | 0.020 |
| 4096 | 0.352 | 0.081 | 0.084 | 0.055 |
| 16384 | 0.355 | 0.301 | 0.309 | 0.214 |

The H200 table has a smaller floor of the same kind, 0.06 to 0.09 ms.

A time that does not depend on size, and is longest for the first and smallest case, points to a cost outside the kernel, such as a launch or compile step inside the timed region. That is a guess: the collector was not run.

## Why it matters

`fp8_block` is the default for models published in that format, and decode runs two such projections per layer on 100 to 200 tokens. For MiniMax-M2.5 at 4K on 4 GPUs they add 41 ms to a 71 ms step. The FastAFD paper ([2611.07149](https://arxiv.org/abs/2611.07149), Table A13) measured 3.8 ms for all kernels of that kind together. Against the paper's co-located vLLM runs the default setting is 60% low on the 18 rows it covers. With `--gemm-quant-mode bfloat16` it is 13% low.

## Reproduce

```
aiconfigurator cli estimate --system gb200 --backend vllm --model MiniMaxAI/MiniMax-M2.5 \
    --estimate-mode static_gen --isl 4096 --osl 1024 --kvcache-quant-mode bfloat16 \
    --tp 1 --etp 1 --bs 94 --dp 4 --ep 4 --detail time,source
```

`generation_qkv_gemm` and `generation_proj_gemm` show at about 1% of the hardware limit and carry the `silicon` label.

## Suggested fix

1. Collect the `fp8_block` rows again with warm-up iterations and only the kernel inside the timed region.
2. Add a check when tables are collected: flag a precision whose small-matrix latency is more than five times that of the others.
