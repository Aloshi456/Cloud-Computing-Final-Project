"""CHIP as an MCP server, for any MCP client.

    chip mcp                 stdio transport (the client launches this process)
    chip serve               streamable HTTP at http://<host>:<port>/mcp, next to the REST API

The tools are thin wrappers over ``service.py`` and ``orchestrator.py``; the REST API in
``api.py`` wraps the same functions, so the two cannot drift apart.

On stdio, stdout carries the protocol.  Nothing in this module may print to it.
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from .runtime import Runtime

INSTRUCTIONS = (
    "CHIP ranks approved debug actions for failed server tests. Typical flow: open_case with the failure, "
    "then triage to get the ranked actions, then record_outcome after the technician tries one. "
    "record_outcome returns the next ranking when the action did not fix the unit. "
    "The four lower-level CLM tools (embed, similar_cases, rank_actions, confidence) take either a case_id "
    "or an inline state object with platform, firmware, test_stage, failure_code, log_text and tried "
    "(a list of action ids already tried)."
)


def build_server(rt: Runtime, **kwargs: Any) -> MCPServer:
    mcp = MCPServer("chip", instructions=INSTRUCTIONS, **kwargs)

    @mcp.tool()
    def embed(text: str) -> dict:
        """Embed cleaned log text or an action's SOP text with the CLM encoder. Returns the vector."""
        vec = rt.service.embed(text)
        return {"dim": len(vec), "encoder": rt.encoder.name, "vector": vec}

    @mcp.tool()
    def similar_cases(case_id: str | None = None, state: dict | None = None, k: int = 5) -> dict:
        """Top-k past resolved cases most similar to a failure, with their fix, similarity and outcome."""
        s = rt.service.resolve_state(case_id, state)
        return {"cases": rt.service.similar_cases(s, k, exclude=s.get("case_id"))}

    @mcp.tool()
    def rank_actions(case_id: str | None = None, state: dict | None = None, top_n: int = 3) -> dict:
        """Approved, untried actions ranked by calibrated p_success, with support and the SOP each maps to."""
        s = rt.service.resolve_state(case_id, state)
        return rt.service.rank_actions(s, top_n=top_n, exclude=s.get("case_id"))

    @mcp.tool()
    def confidence(ranking: dict) -> dict:
        """Given a rank_actions result, return high or low plus the reason for each signal."""
        return rt.service.confidence(ranking)

    @mcp.tool()
    def open_case(serial: str, platform: str, firmware: str, test_stage: str, failure_code: str,
                  log_text: str, slot: str | None = None) -> dict:
        """Open a case for a new test failure. Returns the case_id to use with triage."""
        return {"case_id": rt.open_case(serial, platform, firmware, test_stage, failure_code, log_text, slot)}

    @mcp.tool()
    def triage(case_id: str) -> dict:
        """Run the full sequence for an open case: CLM ranking, confidence check, LLM review when
        confidence is low or two actions have failed, validation. Returns up to three ranked actions,
        each tagged with its source (clm or llm), a reason and citations."""
        return rt.orchestrator.triage(case_id)

    @mcp.tool()
    def record_outcome(case_id: str, action_id: str, outcome: str, time_min: float | None = None,
                       parts: str | None = None) -> dict:
        """Record that an action was tried. outcome is 'fixed' or 'not_fixed'. Writes one row to the
        case store. If not fixed, returns the re-ranked list for the next attempt."""
        return rt.orchestrator.record_outcome(case_id, action_id, outcome, time_min=time_min, parts=parts)

    @mcp.tool()
    def escalate(case_id: str) -> dict:
        """Close a case as escalated and return a pre-filled ticket draft with every action tried.
        The draft is not sent anywhere."""
        return rt.orchestrator.escalate(case_id)

    @mcp.tool()
    def resolve_escalation(case_id: str, action_id: str, time_min: float | None = None,
                           parts: str | None = None) -> dict:
        """Record the fix an engineer found for an escalated case, so the next retrain can learn
        from it. The case stays escalated; this adds one row with source 'engineer'."""
        return rt.orchestrator.resolve_escalation(case_id, action_id, time_min=time_min, parts=parts)

    @mcp.tool()
    def get_case(case_id: str) -> dict:
        """A case with its full action history."""
        return rt.store.get_case(case_id)

    return mcp
