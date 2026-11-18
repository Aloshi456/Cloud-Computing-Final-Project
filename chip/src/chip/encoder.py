"""Text encoders behind one interface: ``embed(texts) -> [n, dim] L2-normalised float32``.

* ``LocalEncoder``         a Hugging Face model in-process (default BAAI/bge-base-en-v1.5, 768-d)
* ``OpenAICompatEncoder``  any OpenAI-compatible ``/v1/embeddings`` URL: Ollama, Databricks
                           model serving, vLLM
* ``HashEncoder``          hashed n-grams, no model; for tests only, its numbers mean nothing
* ``CachedEncoder``        on-disk cache around any of the above, keyed by model + text

Heads are trained against one encoder and only make sense with that encoder.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path

import numpy as np

from .config import Settings


def _l2(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)


class EncoderError(RuntimeError):
    pass


class HashEncoder:
    """Deterministic lexical features.  Lets tests run with no download and no GPU."""

    def __init__(self, dim: int = 768):
        self.dim, self.name = dim, f"hash-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = text.lower().split()
            grams = words + [" ".join(p) for p in zip(words, words[1:])]
            for g in grams:
                h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big")
                out[row, h % self.dim] += 1.0 if (h >> 40) & 1 else -1.0
        return _l2(out)


class LocalEncoder:
    """CLS-pooled sentence encoder through ``transformers`` (loaded on first use)."""

    def __init__(self, model: str = "BAAI/bge-base-en-v1.5", max_tokens: int = 512, batch: int = 32,
                 device: str | None = None):
        self.name, self.max_tokens, self.batch, self._device = model, max_tokens, batch, device
        self._model = self._tok = None
        self._lock = threading.Lock()
        self.dim = 768

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel, AutoTokenizer
            self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            try:        # cached copy first: an on-prem box may have no route to the Hub
                self._tok = AutoTokenizer.from_pretrained(self.name, local_files_only=True)
                model = AutoModel.from_pretrained(self.name, local_files_only=True)
            except OSError:
                self._tok = AutoTokenizer.from_pretrained(self.name)
                model = AutoModel.from_pretrained(self.name)
            self._model = model.eval().to(self._device)
            self.dim = int(self._model.config.hidden_size)

    def embed(self, texts: list[str]) -> np.ndarray:
        import torch
        with self._lock:
            self._load()
            out = []
            with torch.inference_mode():
                for i in range(0, len(texts), self.batch):
                    enc = self._tok(texts[i:i + self.batch], padding=True, truncation=True,
                                    max_length=self.max_tokens, return_tensors="pt").to(self._device)
                    out.append(self._model(**enc).last_hidden_state[:, 0].float().cpu().numpy())
        return _l2(np.concatenate(out)) if out else np.zeros((0, self.dim), dtype=np.float32)


class OpenAICompatEncoder:
    """``POST <url> {"model", "input": [...]}`` -> ``data[i].embedding``."""

    def __init__(self, url: str, model: str, api_key: str = "", batch: int = 32, timeout: float = 120.0):
        import requests
        self.url, self.name, self.batch, self.timeout = url, model, batch, timeout
        self.session = requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.dim = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        import requests
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i:i + self.batch]
            try:
                r = self.session.post(self.url, json={"model": self.name, "input": chunk}, timeout=self.timeout)
            except requests.RequestException as e:
                raise EncoderError(f"encoder unreachable at {self.url}: {e}") from e
            if r.status_code != 200:
                raise EncoderError(f"encoder error {r.status_code}: {r.text[:300]}")
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            rows += [d["embedding"] for d in data]
        out = _l2(np.asarray(rows, dtype=np.float32))
        self.dim = out.shape[1] if len(out) else self.dim
        return out


class CachedEncoder:
    """Persist embeddings so a restart or a re-run of training does not re-encode."""

    def __init__(self, inner, path: str | Path):
        self.inner, self.name = inner, inner.name
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        return self.inner.dim

    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.name}\x00{text}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        found: dict[str, np.ndarray] = {}
        with self._lock:
            uniq = list(dict.fromkeys(keys))
            for i in range(0, len(uniq), 500):
                part = uniq[i:i + 500]
                q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})"
                for k, blob in self._db.execute(q, part):
                    found[k] = np.frombuffer(blob, dtype=np.float32)
        todo = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in found))
        if todo:
            vecs = self.inner.embed(todo)
            with self._lock:
                self._db.executemany("INSERT OR REPLACE INTO emb(key, vec) VALUES (?,?)",
                                     [(self._key(t), v.astype(np.float32).tobytes()) for t, v in zip(todo, vecs)])
                self._db.commit()
            for t, v in zip(todo, vecs):
                found[self._key(t)] = v
        if not texts:
            return np.zeros((0, self.inner.dim), dtype=np.float32)
        return np.stack([found[k] for k in keys]).astype(np.float32)


def make_encoder(settings: Settings, cache: bool = True):
    backend = settings.encoder_backend
    if backend == "hash":
        return HashEncoder()
    if backend == "local":
        enc = LocalEncoder(settings.encoder_model, settings.encoder_max_tokens)
    elif backend == "openai":
        enc = OpenAICompatEncoder(settings.encoder_url, settings.encoder_model, settings.encoder_api_key)
    else:
        raise ValueError(f"unknown CHIP_ENCODER {backend!r}; expected local, openai or hash")
    return CachedEncoder(enc, settings.emb_cache_path) if cache else enc
