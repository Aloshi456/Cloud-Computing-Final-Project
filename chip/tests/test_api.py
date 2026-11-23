"""HTTP layer: API-key auth and the MCP endpoint's allowed hosts.  Hash encoder, no LLM."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from chip.api import create_app
from chip.config import Settings
from chip.encoder import HashEncoder
from chip.runtime import build_runtime
from chip.store import CaseStore
from chip.synth import generate

KEY = "test-key-123"
STATE = {"platform": "P1", "firmware": "4.5", "test_stage": "System Test",
         "failure_code": "DIMM_INIT_FAIL", "log_text": "DIMM B2 failed memory training", "tried": []}
MCP_INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "0"}}}
MCP_HEADERS = {"accept": "application/json, text/event-stream"}


def _client(tmp_path, **settings) -> TestClient:
    s = Settings(data_dir=tmp_path, encoder_backend="hash", **settings)
    generate(CaseStore(s.db_path), n_cases=60, seed=3)
    return TestClient(create_app(build_runtime(s, encoder=HashEncoder(), llm=None)))


@pytest.fixture()
def secured(tmp_path):
    with _client(tmp_path, api_key=KEY, allowed_hosts=["testserver"]) as c:
        yield c


def test_no_key_configured_leaves_api_open(tmp_path):
    with _client(tmp_path) as c:
        assert c.post("/v1/rank_actions", json={"state": STATE}).status_code == 200


def test_health_is_open_with_a_key_configured(secured):
    assert secured.get("/health").json()["ok"] is True


@pytest.mark.parametrize("auth", [None, "Bearer wrong", f"Basic {KEY}", KEY])
def test_rest_rejects_missing_or_bad_key(secured, auth):
    headers = {"authorization": auth} if auth else {}
    r = secured.post("/v1/rank_actions", json={"state": STATE}, headers=headers)
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_rest_accepts_bearer_key(secured):
    r = secured.post("/v1/rank_actions", json={"state": STATE}, headers={"authorization": f"Bearer {KEY}"})
    assert r.status_code == 200 and r.json()["actions"]


def test_mcp_requires_key(secured):
    assert secured.post("/mcp/", json=MCP_INIT, headers=MCP_HEADERS).status_code == 401
    r = secured.post("/mcp/", json=MCP_INIT, headers={**MCP_HEADERS, "authorization": f"Bearer {KEY}"})
    assert r.status_code == 200


def test_mcp_rejects_unlisted_host(tmp_path):
    with _client(tmp_path) as c:            # TestClient sends Host: testserver, which is not allowed
        assert c.post("/mcp/", json=MCP_INIT, headers=MCP_HEADERS).status_code == 421
        local = c.post("/mcp/", json=MCP_INIT, headers={**MCP_HEADERS, "host": "localhost:8710"})
        assert local.status_code == 200


def test_mcp_accepts_configured_host_with_or_without_port(tmp_path):
    with _client(tmp_path, allowed_hosts=["chip.example.io"]) as c:
        for host in ("chip.example.io", "chip.example.io:443"):
            r = c.post("/mcp/", json=MCP_INIT, headers={**MCP_HEADERS, "host": host})
            assert r.status_code == 200, host
