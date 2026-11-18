# Running CLM on Windows (or a GPU smaller than 24 GB)

The quickstart serves the Qwen3-8B encoder with `vllm serve`. That does not work when:

* **you are on native Windows**: vLLM ships no Windows build. `pip install vllm` succeeds,
  but `vllm serve` fails with `ModuleNotFoundError: No module named 'vllm._C_stable_libtorch'`.
* **your GPU has less than ~18 GB**: Qwen3-8B is ~16 GB in bf16.

`tools/hf_embed_server.py` replaces it. It is a small Hugging Face `transformers` server
with the same `/v1/embeddings` API on the same port, LAST-token pooling and bf16 weights.
Layers that do not fit in VRAM stay in system RAM and are streamed to the GPU, so the full
model runs on an 8 GB card. `clm-serve`, `CLMClient`, `Engine` and `train/` work against it
unchanged.

Needs: NVIDIA GPU (8 GB is enough), ~20 GB free RAM, ~20 GB disk.

## One-time setup (PowerShell, from the repo root)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
# 1. CUDA build of PyTorch (the default Windows wheel is CPU-only)
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. encoder + CLM deps. CLM is installed with --no-deps so pip does not pull in vLLM
.\.venv\Scripts\python -m pip install "transformers>=4.51" accelerate "huggingface_hub[hf_xet]" numpy requests fastapi uvicorn pyarrow httpx
.\.venv\Scripts\python -m pip install --no-deps -e .
# 3. weights (~16 GB, into %USERPROFILE%\.cache\huggingface)
.\.venv\Scripts\hf download Qwen/Qwen3-8B
```

Check: `.\.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"` prints `True`.

## Run

```powershell
# terminal 1: encoder on :8090 (takes ~1 min to load)
.\serve_qwen3_8b_windows.ps1
# terminal 2: CLM API + playground on :8700
.\.venv\Scripts\clm-serve
```

Then open http://localhost:8700/, or use `CLMClient()` as in the README.

Options: `$env:GPU_MEM=7` puts more layers in VRAM (faster, less headroom).
`$env:MAXLEN=8192` allows longer states. Pass `clm-serve --max-tokens 8192` to match.

## What to expect

* **Speed**: a cold request takes ~5–8 s on an RTX 4070 Laptop (8 GB), because most layers
  are streamed from RAM. Repeat texts come from CLM's cache in milliseconds. vLLM on a 24 GB
  GPU is far faster. Use that for throughput work.
* **Parity with vLLM**: pooling, dtype and tokenization follow vLLM's `--runner pooling`
  behaviour, but bit-level parity with a vLLM-served encoder has **not** been verified. The
  head's logit scale (up to 100× cosine) amplifies small embedding differences, so expect
  answers to differ somewhat from a vLLM deployment. The README's sample output is not a
  usable reference: its token counts (106 cold / 38 warm) cannot be produced by the current
  code on that request, which gives 98 cold / 0 warm with any encoder.
