# CHIP prototype slice

The core loop from `../Mock architecture.md`: a case store, a CLM service that ranks
approved debug actions, an LLM handoff for low-confidence cases, and write-back of every
outcome. It is exposed as a REST API and as an MCP server.

**All data here is synthetic** (`src/chip/synth.py`). The evaluation numbers show that the
plumbing works. They say nothing about real failures.

## Run

From the repo root, in PowerShell:

```powershell
.\.venv\Scripts\python -m pip install --no-deps -e chip      # plus: pip install "mcp>=2" pytest httpx
.\.venv\Scripts\chip synth        # 600 fake cases -> chip\data\case_store.sqlite
.\.venv\Scripts\chip train        # heads + p_success calibration + gate thresholds
.\.venv\Scripts\chip eval         # replay evaluation on the newest 15% of cases
.\.venv\Scripts\chip demo         # two fresh failures through the full loop (uses the LLM)
.\.venv\Scripts\chip serve        # REST on :8710, MCP at http://127.0.0.1:8710/mcp/
.\.venv\Scripts\chip mcp          # MCP over stdio, for clients that launch the server
.\.venv\Scripts\python -m pytest chip
```

`chip demo` and `chip serve` write new cases to the store. Set `CHIP_DATA_DIR` to a copy
if you want to keep the generated store unchanged.

## Docker

From the repo root (CPU only; the bge encoder is baked into the image, about 2.4 GB):

```bash
docker build -t chip .
docker run --rm -p 8710:8710 -v chip-data:/data chip
curl localhost:8710/health
```

On first start an empty `/data` volume is seeded from `chip/data`. Anywhere but your own machine, also pass
`-e CHIP_API_KEY=...` and, behind a real hostname, `-e CHIP_ALLOWED_HOSTS=<hostname>`. Pass `-e CHIP_LLM_BASE_URL=...`
and friends for the LLM handoff. Other commands work the same way, e.g.
`docker run --rm -v chip-data:/data chip eval`. CI (`.github/workflows/ci.yml`) runs the tests,
builds the image and smoke-tests `/health` on every push and pull request.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `CHIP_DATA_DIR` | `chip/data` | Store, checkpoint, calibration, embedding cache |
| `CHIP_ENCODER` | `local` | `local` (transformers), `openai` (any `/v1/embeddings` URL), `hash` (tests) |
| `CHIP_ENCODER_MODEL` | `BAAI/bge-base-en-v1.5` | 768-d. With `openai`, the served model name |
| `CHIP_ENCODER_URL` | `http://localhost:11434/v1/embeddings` | Used with `CHIP_ENCODER=openai` |
| `CHIP_LLM_BASE_URL` | `http://localhost:11434/v1` | Ollama. Databricks: `https://<workspace>/serving-endpoints` |
| `CHIP_LLM_MODEL` | `gemma3:4b` | Model or serving endpoint name |
| `CHIP_LLM_API_KEY` | empty | Bearer token, for Databricks |
| `CHIP_API_KEY` | empty | If set, every route except `/health` (REST and `/mcp/`) needs `Authorization: Bearer <key>`. Empty leaves the API open: localhost only |
| `CHIP_ALLOWED_HOSTS` | empty | Comma-separated hostnames `/mcp/` accepts besides localhost (DNS-rebinding protection; other hosts get 421) |
| `CHIP_RELOAD_SECONDS` | `60` | How often `chip serve` checks for a model promoted by `chip retrain`; `0` turns it off |

Heads are trained against one encoder. Change the encoder and you must run `chip train` again.
`chip train` overwrites the live model; restart `chip serve` after it. `chip retrain` trains on a
snapshot, promotes only if the new heads are no worse, and a running `chip serve` reloads them on its own.

## MCP tools

`open_case`, `triage`, `record_outcome`, `escalate`, `get_case`, and the four CLM tools
`embed`, `similar_cases`, `rank_actions`, `confidence`. The CLM tools take a `case_id` or an
inline `state` (`platform`, `firmware`, `test_stage`, `failure_code`, `log_text`, `slot`,
`tried`). The REST routes in `src/chip/api.py` wrap the same functions.

## How it maps to the mock

| Mock | Here |
| --- | --- |
| Case store schema | View `case_store` in SQLite, the mock's 17 columns, one row per attempted action |
| `embed` / `similar_cases` / `rank_actions` / `confidence` | `service.py` |
| Six-step handoff, payload, validator | `orchestrator.py` |
| Feedback loop | `record_outcome` writes one row and reranks; closed cases join the retrieval index |
| Scheduled retrain, promote only if better | `chip retrain` (validation top-1 against the live heads); on Azure a scheduled job, see `deploy/README.md` |

## Stubbed or simplified

- Ingestion from MTT, Jira, Confluence and MongoDB. The store is filled by the generator.
- The technician panel. `chip demo` prints what the panel would show.
- Jira. `escalate` returns a ticket draft from a template and sends nothing.
- Authentication is one shared API key (`CHIP_API_KEY`), not per-user accounts. `chip mcp` (stdio) needs none.
- The slot is appended to every action name that takes one, so an unrelated low-ranked
  action can read oddly (for example "Reseat fan B2" on a DIMM failure).
