"""REST API for the CLM service and the orchestrator, with the MCP server mounted at ``/mcp``.

    POST /v1/embed            {"text"}                              -> {"dim", "encoder", "vector"}
    POST /v1/similar_cases    {"case_id" | "state", "k"}            -> {"cases": [...]}
    POST /v1/rank_actions     {"case_id" | "state", "top_n"}        -> ranking (the mock's shape)
    POST /v1/confidence       {"ranking"}                           -> {"confidence", "signals", "reasons"}
    POST /v1/cases            {serial, platform, ...}               -> {"case_id"}
    GET  /v1/cases/{case_id}                                        -> case with its action history
    POST /v1/triage           {"case_id"}                           -> ranked actions for the panel
    POST /v1/outcome          {"case_id", "action_id", "outcome"}   -> row written, next ranking
    POST /v1/escalate         {"case_id"}                           -> ticket draft (not sent)
    GET  /health
"""
from __future__ import annotations

import contextlib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .encoder import EncoderError
from .mcp_server import build_server
from .runtime import Runtime


class EmbedIn(BaseModel):
    text: str


class StateIn(BaseModel):
    case_id: str | None = None
    state: dict | None = None
    k: int = 5
    top_n: int = 3


class ConfidenceIn(BaseModel):
    ranking: dict


class CaseIn(BaseModel):
    serial: str
    platform: str
    firmware: str
    test_stage: str
    failure_code: str
    log_text: str
    slot: str | None = None


class CaseRef(BaseModel):
    case_id: str


class OutcomeIn(BaseModel):
    case_id: str
    action_id: str
    outcome: str
    source: str | None = None
    time_min: float | None = None
    parts: str | None = None
    retest_result: str | None = None


def _guard(fn):
    """Map domain errors to HTTP status codes."""
    try:
        return fn()
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except (ValueError, TypeError) as e:
        raise HTTPException(422, str(e)) from e
    except EncoderError as e:
        raise HTTPException(502, str(e)) from e


def create_app(rt: Runtime, mcp: bool = True) -> FastAPI:
    server = build_server(rt) if mcp else None
    mcp_app = server.streamable_http_app(streamable_http_path="/") if server else None

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if server is None:
            yield
            return
        async with server.session_manager.run():       # a mounted app's own lifespan does not run
            yield

    app = FastAPI(title="CHIP prototype API", version="0.1.0", lifespan=lifespan)
    app.state.runtime = rt

    @app.get("/health")
    def health():
        return rt.health()

    @app.post("/v1/embed")
    def embed(body: EmbedIn):
        vec = _guard(lambda: rt.service.embed(body.text))
        return {"dim": len(vec), "encoder": rt.encoder.name, "vector": vec}

    @app.post("/v1/similar_cases")
    def similar_cases(body: StateIn):
        def run():
            s = rt.service.resolve_state(body.case_id, body.state)
            return {"cases": rt.service.similar_cases(s, body.k, exclude=s.get("case_id"))}
        return _guard(run)

    @app.post("/v1/rank_actions")
    def rank_actions(body: StateIn):
        def run():
            s = rt.service.resolve_state(body.case_id, body.state)
            return rt.service.rank_actions(s, top_n=body.top_n, exclude=s.get("case_id"))
        return _guard(run)

    @app.post("/v1/confidence")
    def confidence(body: ConfidenceIn):
        return _guard(lambda: rt.service.confidence(body.ranking))

    @app.post("/v1/cases")
    def open_case(body: CaseIn):
        return {"case_id": _guard(lambda: rt.open_case(**body.model_dump()))}

    @app.get("/v1/cases/{case_id}")
    def get_case(case_id: str):
        return _guard(lambda: rt.store.get_case(case_id))

    @app.post("/v1/triage")
    def triage(body: CaseRef):
        return _guard(lambda: rt.orchestrator.triage(body.case_id))

    @app.post("/v1/outcome")
    def outcome(body: OutcomeIn):
        return _guard(lambda: rt.orchestrator.record_outcome(**body.model_dump()))

    @app.post("/v1/escalate")
    def escalate(body: CaseRef):
        return _guard(lambda: rt.orchestrator.escalate(body.case_id))

    if mcp_app is not None:
        app.mount("/mcp", mcp_app)
    return app
