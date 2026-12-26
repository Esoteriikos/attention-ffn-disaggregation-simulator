# GPU runbook

Three measurements on real GPUs, cheapest first. Each script writes a JSON file to `results/` with the measured value next to what afdsim predicts for the same GPUs, bytes and batch. Run times are estimates and leave out downloads.

## Hardware

| | Needed | Fills |
|---|---|---|
| Steps 1 and 2 | Two nodes of 8 NVLink GPUs with one RDMA network card per GPU (2 x 8 H100 or H200). One 8-GPU node also works and covers the rows inside a node. | README rows 1 and 2 |
| Step 3 | One node of 8 H100 or H200 GPUs | README row 3 |

`--hardware` names an afdsim pool: `h100-ib`, `h800-roce`, `a100-ib` or `b200-ib`, or a path to your own YAML file for other machines.

## Set up, on every node

```
git clone https://github.com/Esoteriikos/attention-ffn-disaggregation-simulator
cd attention-ffn-disaggregation-simulator
python3 -m venv .venv && . .venv/bin/activate
pip install -e . torch numpy
nvidia-smi topo -m
```

About 5 minutes. The last command shows which network card belongs to which GPU. Keep its output with the results.

Set `HOST` to the first node's address on both nodes, and `RANK` to 0 on the first and 1 on the second. For one node, replace the first line of the commands below with `torchrun --standalone --nproc-per-node 8 \` and leave out the `--rdzv` line.

## 1. Links and expert exchanges

Run on both nodes at the same time. About 5 minutes.

```
torchrun --nnodes 2 --nproc-per-node 8 --node-rank $RANK \
    --rdzv-backend c10d --rdzv-endpoint $HOST:29500 \
    scripts/gpu/exchange.py --hardware h100-ib --out results/gpu-exchange.json
```

It answers:

- What are the latency and bandwidth inside a node, on one rail, and across rails? Put these into `src/afdsim/presets/hardware/links.yaml` if they differ from what is there.
- Does the busiest-link model predict the time of an exchange between many GPUs?

## 2. Decode step, co-located against attention-FFN

Run on both nodes at the same time. About 15 minutes.

```
torchrun --nnodes 2 --nproc-per-node 8 --node-rank $RANK \
    --rdzv-backend c10d --rdzv-endpoint $HOST:29500 \
    scripts/gpu/decode_step.py --hardware h100-ib --model qwen3-30b-a3b \
    --out results/gpu-decode-step.json
```

It builds 8 decode layers with the shapes of Qwen3-30B-A3B and random weights, fills a 4,096-token KV cache, and times the step with the experts on every GPU and with the experts on a half and a quarter of them. Both layouts use the same PyTorch kernels, so `tokens_per_ms_per_gpu` compares them directly.

These are plain PyTorch kernels in BF16. The shipped overheads were fitted to tuned engines, so expect the absolute times to be longer than predicted. The ratio between the layouts is the result to read.

If memory runs out, lower `--batches` or `--context`.

## 3. Serving with vLLM

One node. About 60 minutes: two layouts, a warm-up and six 2-minute runs for each, plus loading.

```
pip install "vllm==0.36.0" nixl
git clone --depth 1 --branch v0.36.0 https://github.com/vllm-project/vllm .work/vllm-source
python scripts/gpu/serving.py --hardware h100-ib --gpus 8 \
    --proxy .work/vllm-source/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
    --out results/gpu-serving.json
```

Use a separate virtual environment if vLLM asks for another PyTorch version. The script downloads Qwen3-30B-A3B (about 60 GB), serves it co-located on 8 GPUs and then as 4 prefill and 4 decode GPUs, and bisects the request rate for the highest load that keeps the 99th percentile of time to first token under 1 second and the mean time per output token under 50 ms. Server logs are in `.work/serving/`.

vLLM 0.36.0 has no attention-FFN mode, which is why step 2 measures that layout with its own layers.

## After the runs

1. Commit the JSON files in `results/`.
2. Fill the three rows in the README table from them. Put GPU, driver, PyTorch, NCCL and vLLM versions beside the numbers.
3. Refit if the machine is a new GPU type: the overheads in `src/afdsim/presets/hardware/calibration.yaml` come from GB200.
