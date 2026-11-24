"""Wire the components together once, for the REST API, the MCP server and the CLI."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .config import Settings
from .encoder import make_encoder
from .llm import ChatClient
from .orchestrator import Orchestrator
from .service import ClmService
from .store import CaseStore


@dataclass
class Runtime:
    settings: Settings
    store: CaseStore
    encoder: object
    service: ClmService
    llm: ChatClient | None
    orchestrator: Orchestrator
    _loaded: tuple = field(default=(), repr=False)     # model files the service was built from
    _seen: tuple = field(default=(), repr=False)       # model files at the previous check

    def open_case(self, serial: str, platform: str, firmware: str, test_stage: str, failure_code: str,
                  log_text: str, slot: str | None = None) -> str:
        return self.store.open_case(self.store.next_case_id(), str(serial), platform, firmware, test_stage,
                                    failure_code, log_text, slot)

    def health(self) -> dict:
        return {"ok": True, "store": self.store.counts(), "encoder": self.encoder.name,
                "heads_trained": self.service.trained, "model_updated": model_updated(self.settings), "calibrated": self.service.calibration is not None,
                "indexed_cases": len(self.service.case_ids),
                "llm": {"base_url": self.llm.base_url, "model": self.llm.model} if self.llm else None}

    def reload_if_changed(self) -> bool:
        """Swap in a checkpoint and calibration that ``chip retrain`` promoted since the last load.

        A change is acted on only once the files look the same on two calls in a row, so a
        check that lands between the two renames of a promotion never loads half of it.
        Requests already running finish on the old service.
        """
        sig = model_signature(self.settings)
        if sig == self._loaded or sig != self._seen:
            self._seen = sig
            return False
        try:
            service = ClmService(self.settings, self.store, self.encoder)
        except Exception as e:                      # keep serving the old model
            print(f"[chip] could not load the new model, keeping the old one: {e}", file=sys.stderr, flush=True)
            self._loaded = sig
            return False
        self.service = self.orchestrator.service = service
        self._loaded = sig
        print(f"[chip] loaded the retrained model ({model_updated(self.settings)})", file=sys.stderr, flush=True)
        return True


def model_signature(settings: Settings) -> tuple:
    return tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None
                 for p in (settings.ckpt_path, settings.calib_path))


def model_updated(settings: Settings) -> str | None:
    p = settings.ckpt_path
    return datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds") if p.exists() else None


def build_runtime(settings: Settings | None = None, encoder=None, llm="default") -> Runtime:
    settings = settings or Settings()
    store = CaseStore(settings.db_path)
    encoder = encoder or make_encoder(settings)
    if llm == "default":
        llm = ChatClient(settings.llm_base_url, settings.llm_model, settings.llm_api_key, settings.llm_timeout)
    service = ClmService(settings, store, encoder)
    sig = model_signature(settings)
    return Runtime(settings, store, encoder, service, llm, Orchestrator(settings, store, service, llm), sig, sig)
