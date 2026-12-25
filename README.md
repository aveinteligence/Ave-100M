# Ave 100M

**Ave 100M** is a DeepSeek-style Reasoning Mixture-of-Experts (MoE) language model (~100M active / ~351M total parameters) built for training on an NVIDIA **Tesla M10** (4×8 GB Maxwell `sm_50`) using [`paralelism`](https://github.com/prankapple/paralelism).

## Architecture
- **Backbone**: `d_model=768`, `12` layers, GQA (`12` Q / `4` KV heads), RoPE, RMSNorm, SwiGLU, `max_seq_len=1024`
- **MoE FFN**: `1` shared expert (`d_ff=1024`) + `12` routed experts (`d_ff=768`, `top_k=2`) with DeepSeek-V3 aux-loss-free dynamic router bias balancing
- **Parallelism**: `AveForCausalLM` subclasses `nn.Sequential` so `paralel([0, 1, 2, 3], strategy="pipeline", chunks=4)` automatically shards layers across all 4 M10 GPUs (~1.4 GB static VRAM/GPU) with concurrent GPipe micro-batch wavefronts.
- **Tokenizer**: 32K vocab extended with `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<|pad|>`

## Setup
```powershell
pip install -r requirements.txt
```

Set your Hugging Face token via environment variable (never hardcode it):
```powershell
$env:HF_TOKEN = "hf_..."
```

## 1. Quick Smoke Test (Verify Hardware, Save/Reload & Throughput)
```powershell
python pretrain.py --smoke-test
python sft.py --smoke-test --base-dir exports/base
```

## 2. Stage 1 — Pretrain Base Model (~600M tokens on 4× Tesla M10)
```powershell
python pretrain.py --gpus 0,1,2,3 --strategy pipeline --chunks 4 --target-tokens 600000000
```
Resume from the latest rolling checkpoint if interrupted:
```powershell
python pretrain.py --gpus 0,1,2,3 --strategy pipeline --chunks 4 --resume checkpoints/base/latest.pt
```

## 3. Stage 2 — Reasoning SFT (`<think>...</think>` Instruct Model)
```powershell
python sft.py --gpus 0,1,2,3 --strategy pipeline --chunks 4 --base-dir exports/base --target-tokens 50000000
```

## 4. Evaluate & Chat
```powershell
python eval.py --model-dir exports/instruct
python chat.py --model-dir exports/instruct
```

## 5. Export GGUF (`Q8_0` & `Q4_K_M`) & Push to `https://huggingface.co/aveai/Ave-100M`
`Q8_0` exports directly in Python via `gguf`; `Q4_K_M` uses `llama-quantize.exe` from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) (put it on `PATH` or pass `--llama-quantize path\to\llama-quantize.exe`):
```powershell
python export_gguf.py --variant both --llama-quantize path\to\llama-quantize.exe
```

You can pass `--push-to-hub` directly to `pretrain.py` / `sft.py` (which also runs GGUF export automatically), or push both exported variants (safetensors + GGUF) together:
```powershell
python push_to_hub.py --variant both --repo-id aveai/Ave-100M --llama-quantize path\to\llama-quantize.exe
```
- `exports/base` (including `gguf/ave-100m-base-q8_0.gguf` & `q4_k_m`) uploads to `https://huggingface.co/aveai/Ave-100M/tree/main/base`
- `exports/instruct` (including `gguf/ave-100m-instruct-q8_0.gguf` & `q4_k_m`) uploads to `https://huggingface.co/aveai/Ave-100M/tree/main/instruct`
