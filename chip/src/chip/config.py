"""Settings, all overridable from the environment (``CHIP_*``)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

CHIP_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("CHIP_DATA_DIR", str(CHIP_ROOT / "data"))))

    # encoder: "local" (transformers, in-process), "openai" (any /v1/embeddings URL), "hash" (tests only)
    encoder_backend: str = field(default_factory=lambda: _env("CHIP_ENCODER", "local"))
    encoder_model: str = field(default_factory=lambda: _env("CHIP_ENCODER_MODEL", "BAAI/bge-base-en-v1.5"))
    encoder_url: str = field(default_factory=lambda: _env("CHIP_ENCODER_URL", "http://localhost:11434/v1/embeddings"))
    encoder_api_key: str = field(default_factory=lambda: _env("CHIP_ENCODER_API_KEY", ""))
    encoder_max_tokens: int = 512

    # LLM for the low-confidence handoff: any OpenAI-compatible chat endpoint.
    #   Ollama:      http://localhost:11434/v1
    #   Databricks:  https://<workspace>/serving-endpoints   (CHIP_LLM_API_KEY = access token)
    llm_base_url: str = field(default_factory=lambda: _env("CHIP_LLM_BASE_URL", "http://localhost:11434/v1"))
    llm_model: str = field(default_factory=lambda: _env("CHIP_LLM_MODEL", "gemma3:4b"))
    llm_api_key: str = field(default_factory=lambda: _env("CHIP_LLM_API_KEY", ""))
    llm_timeout: float = field(default_factory=lambda: float(_env("CHIP_LLM_TIMEOUT", "180")))

    # HTTP API (chip serve).  An empty api_key leaves the API open: fine on localhost only.
    #   CHIP_API_KEY        clients send "Authorization: Bearer <key>"; /health stays open
    #   CHIP_ALLOWED_HOSTS  comma-separated hostnames the MCP endpoint accepts besides localhost,
    #                       e.g. "chip.example.azurecontainerapps.io"
    api_key: str = field(default_factory=lambda: _env("CHIP_API_KEY", ""))
    allowed_hosts: list[str] = field(default_factory=lambda: [
        h.strip() for h in _env("CHIP_ALLOWED_HOSTS", "").split(",") if h.strip()])
    # how often chip serve checks for a model promoted by `chip retrain`; 0 turns the check off
    reload_seconds: float = field(default_factory=lambda: float(_env("CHIP_RELOAD_SECONDS", "60")))

    # retrieval / ranking
    k_neighbors: int = 15
    top_n: int = 3                 # actions shown to the technician
    handoff_actions: int = 6       # allowed_actions passed to the LLM
    handoff_cases: int = 5
    failed_attempts_for_llm: int = 2

    # confidence gate defaults; ``chip train`` tunes them on the validation split and
    # stores the tuned values next to the calibrator.
    min_top_similarity: float = 0.80
    min_neighbor_agreement: float = 0.60

    @property
    def db_path(self) -> Path:
        return self.data_dir / "case_store.sqlite"

    @property
    def ckpt_path(self) -> Path:
        return self.data_dir / "chip_head.pt"

    @property
    def calib_path(self) -> Path:
        return self.data_dir / "calibration.json"

    @property
    def split_path(self) -> Path:
        return self.data_dir / "split.json"

    @property
    def emb_cache_path(self) -> Path:
        return self.data_dir / "embedding_cache.sqlite"

    @property
    def eval_path(self) -> Path:
        return self.data_dir / "eval_report.json"
