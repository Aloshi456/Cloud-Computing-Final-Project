# Windows / small-GPU counterpart of serve_qwen3_8b.sh.
# vLLM has no native-Windows build and Qwen3-8B (~16 GB bf16) does not fit on an
# 8 GB card, so this runs tools/hf_embed_server.py instead: same /v1/embeddings
# API on the same port, same LAST-token pooling, full bf16 weights (layers that
# do not fit in VRAM are streamed from RAM).
#
# Usage:  .\serve_qwen3_8b_windows.ps1                 # port 8090, 6 GiB VRAM
#         $env:GPU_MEM=7; .\serve_qwen3_8b_windows.ps1
# Then, in a second terminal:  .\.venv\Scripts\clm-serve
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No venv at $root\.venv - see docs/WINDOWS.md for setup." }
$port = if ($env:PORT) { $env:PORT } else { "8090" }
$gpuMem = if ($env:GPU_MEM) { $env:GPU_MEM } else { "6" }
$maxLen = if ($env:MAXLEN) { $env:MAXLEN } else { "2048" }
Write-Host "serving Qwen3-8B pooling (transformers) on port $port, $gpuMem GiB VRAM"
& $py (Join-Path $root "tools\hf_embed_server.py") --port $port --gpu-mem $gpuMem --max-model-len $maxLen
