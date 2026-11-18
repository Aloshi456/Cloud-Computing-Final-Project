"""Drop-in replacement for the vLLM Qwen3-8B pooling server, for machines vLLM
cannot serve: native Windows, or GPUs too small to hold Qwen3-8B (~16 GB bf16).

It speaks the subset of the OpenAI/vLLM embeddings API that ``clm.embedder``
uses (``POST /v1/embeddings``, ``GET /v1/models``) and reproduces vLLM's
``--runner pooling`` output for Qwen3-8B: LAST-token pooling of the final
(post-norm) hidden state, bf16 weights, float32 L2-normalised output. So
``clm-serve`` and ``Engine`` work against it unchanged.

Layers that do not fit in VRAM are kept in system RAM and streamed to the GPU
by accelerate, so full bf16 weights run on an 8 GB card (slower, but exact).

    python tools/hf_embed_server.py                      # :8090, ~6 GiB of VRAM
    python tools/hf_embed_server.py --gpu-mem 7 --port 8090
"""
from __future__ import annotations

import argparse
import base64
import threading
import time

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer


class EmbeddingRequest(BaseModel):
    model: str | None = None
    # strings (clm.embedder) or pre-tokenized id lists (train/embed_utils.ServerBackend), as vLLM accepts
    input: str | list[str] | list[int] | list[list[int]]
    encoding_format: str = "float"
    truncate_prompt_tokens: int | None = None


def build_app(model_id: str, served_name: str, max_len: int, gpu_mem_gib: float,
              cpu_mem_gib: float, token_budget: int) -> FastAPI:
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.truncation_side = "left"  # keep the END of an over-long state: it is what LAST pooling reads
    if torch.cuda.is_available():
        max_memory = {0: f"{gpu_mem_gib}GiB", "cpu": f"{cpu_mem_gib}GiB"}
        model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto",
                                          max_memory=max_memory)
        device = torch.device("cuda:0")
    else:
        model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16)
        device = torch.device("cpu")
    model.eval()
    placement = getattr(model, "hf_device_map", {})
    on_gpu = sum(1 for d in placement.values() if d == 0)
    print(f"[hf-embed] {model_id} loaded: {on_gpu}/{len(placement) or 1} modules resident on GPU, "
          f"rest streamed from RAM" if placement else f"[hf-embed] {model_id} loaded on {device}", flush=True)

    lock = threading.Lock()  # one forward at a time: the GPU is the bottleneck anyway

    @torch.inference_mode()
    def encode(texts: list, limit: int) -> tuple[np.ndarray, int]:
        ids = [list(t)[-limit:] if isinstance(t, list)  # already token ids: keep the tail, like text
               else tok(t, add_special_tokens=True, truncation=True, max_length=limit)["input_ids"]
               for t in texts]
        out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))  # similar lengths -> less padding
        i = 0
        while i < len(order):
            j = i + 1  # grow the micro-batch while (rows x longest row) stays within the token budget
            while j < len(order) and (j + 1 - i) * len(ids[order[j]]) <= token_budget:
                j += 1
            idx = order[i:j]
            width = max(len(ids[k]) for k in idx)
            pad = tok.pad_token_id if tok.pad_token_id is not None else 0
            # RIGHT padding: real tokens keep positions 0..n-1 exactly as in an unbatched vLLM request,
            # and the causal mask means no real token ever attends to the trailing pads.
            batch = torch.full((len(idx), width), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, k in enumerate(idx):
                batch[r, :len(ids[k])] = torch.tensor(ids[k]); mask[r, :len(ids[k])] = 1
            hidden = model(input_ids=batch.to(device), attention_mask=mask.to(device)).last_hidden_state
            last = mask.sum(1).to(hidden.device) - 1
            pooled = hidden[torch.arange(len(idx), device=hidden.device), last].float()
            pooled = torch.nn.functional.normalize(pooled, dim=-1)  # vLLM's embed pooler normalises
            out[idx] = pooled.cpu().numpy()
            i = j
        return out, sum(len(x) for x in ids)

    app = FastAPI(title="hf-embed (vLLM-compatible pooling server)")

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": served_name, "object": "model", "owned_by": "hf-embed",
                                            "max_model_len": max_len}]}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/embeddings")
    def embeddings(req: EmbeddingRequest):
        if req.model not in (None, served_name):
            raise HTTPException(404, f"model {req.model!r} not served (have {served_name!r})")
        inp = req.input
        if isinstance(inp, str) or (inp and isinstance(inp[0], int)):
            inp = [inp]  # one string, or one token-id list
        texts = list(inp)
        if not texts:
            raise HTTPException(400, "input is empty")
        limit = min(req.truncate_prompt_tokens or max_len, max_len)
        t0 = time.perf_counter()
        with lock:
            vecs, n_tok = encode(texts, limit)
        print(f"[hf-embed] {len(texts)} text(s), {n_tok} tokens, {1000 * (time.perf_counter() - t0):.0f} ms",
              flush=True)
        if req.encoding_format == "base64":
            data = [base64.b64encode(v.tobytes()).decode() for v in vecs]
        else:
            data = [v.tolist() for v in vecs]
        return {"object": "list", "model": served_name,
                "data": [{"object": "embedding", "index": i, "embedding": e} for i, e in enumerate(data)],
                "usage": {"prompt_tokens": n_tok, "total_tokens": n_tok}}

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--served-model-name", default="qwen3-8b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=6.0, help="GiB of VRAM for weights (rest stays in RAM)")
    ap.add_argument("--cpu-mem", type=float, default=24.0, help="GiB of system RAM for offloaded weights")
    ap.add_argument("--token-budget", type=int, default=4096, help="max padded tokens per forward pass")
    a = ap.parse_args()
    app = build_app(a.model, a.served_model_name, a.max_model_len, a.gpu_mem, a.cpu_mem, a.token_budget)
    print(f"[hf-embed] serving {a.served_model_name} on http://{a.host}:{a.port}/v1/embeddings", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
