"""Wire the components together once, for the REST API, the MCP server and the CLI."""
from __future__ import annotations

from dataclasses import dataclass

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

    def open_case(self, serial: str, platform: str, firmware: str, test_stage: str, failure_code: str,
                  log_text: str, slot: str | None = None) -> str:
        return self.store.open_case(self.store.next_case_id(), str(serial), platform, firmware, test_stage,
                                    failure_code, log_text, slot)

    def health(self) -> dict:
        return {"ok": True, "store": self.store.counts(), "encoder": self.encoder.name,
                "heads_trained": self.service.trained, "calibrated": self.service.calibration is not None,
                "indexed_cases": len(self.service.case_ids),
                "llm": {"base_url": self.llm.base_url, "model": self.llm.model} if self.llm else None}


def build_runtime(settings: Settings | None = None, encoder=None, llm="default") -> Runtime:
    settings = settings or Settings()
    store = CaseStore(settings.db_path)
    encoder = encoder or make_encoder(settings)
    if llm == "default":
        llm = ChatClient(settings.llm_base_url, settings.llm_model, settings.llm_api_key, settings.llm_timeout)
    service = ClmService(settings, store, encoder)
    return Runtime(settings, store, encoder, service, llm, Orchestrator(settings, store, service, llm))
