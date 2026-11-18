# CHIP mock architecture

Nov 9, 2026 · @Alaa Ahmad

A concrete sketch of the hybrid: where data comes from, how the CLM and LLM talk, and the screen the technician works from.

## System overview

Five sources feed one case store. The CLM reads the store on every failure; the LLM is called only on the CLM's low-confidence handoff; and the technician panel writes every outcome back.

&#91;embedded content: system overview · sources, case store, CLM, LLM, panel\]

## Data layer

All sources land in one case store with a shared schema. Nothing talks to the CLM or LLM directly; they read from the store.

| Source | What it contributes | How it connects | Cadence |
| --- | --- | --- | --- |
| MTT dashboard (test logs) | Failure logs, test stage, firmware, slot/channel, pass/fail after retest | Export or API pull into the lakehouse; parse log text into fields | Hourly batch for the pilot, streaming later |
| Technician action notes (MTT / Microsoft ecosystem) | Free-text actions and outcomes | LLM extraction job turns each note into (X, A, O, X') rows; low-confidence rows go to a review queue | Nightly |
| Jira (escalations) | Engineering actions, root cause, final disposition | Jira REST API or connector; link ticket to the case by serial and date | Nightly |
| Confluence (debug SOPs) | Approved actions and their steps | Page export, chunk by heading, embed with the CLM; keep page ID and version | On page change |
| MongoDB / Azure Data Lake | Existing operational records and system context | Ingest into the lakehouse (Databricks POC) with the enterprise data team | Nightly |
| Action taxonomy | One canonical name per action, mapped to its SOP | Hand-built from clustered note text; owned by test engineering | On review |
|  |  |  |  |

**Case store schema (minimum)**

```csv
case_id,serial,platform,firmware,test_stage,failure_code,log_text,action_seq,action_id,source,outcome,retest_result,time_min,parts,final_disposition,opened_at,closed_at
```

One row per attempted action. `source` records who proposed the action (technician, CLM fast path, LLM) so the evaluation can compare them later.

## CLM service

The CLM runs as one small service with four endpoints. The same service is exposed to Claude Code as an MCP tool during prototyping, so the API is designed once.

| Endpoint | Input | Output |
| --- | --- | --- |
| `embed` | Cleaned log text, or an action's SOP text | 768-d vector |
| `similar_cases` | State X, k | Top-k past cases with their fixes, similarity, and outcome |
| `rank_actions` | State X, list of actions already tried | Approved actions scored and calibrated, with the SOP each maps to |
| `confidence` | The `rank_actions` result | `high` or `low`, plus the reasons (top similarity, neighbor agreement, SOP coverage) |

Example `rank_actions` response for the deck's DIMM example:

```json
{
  "case_id": "C-48213",
  "confidence": "high",
  "signals": {"top_similarity": 0.91, "neighbor_agreement": 0.84, "sop_covered": true},
  "actions": [
    {"action_id": "A-017", "name": "Reseat DIMM B2", "p_success": 0.72, "support": 32, "sop": "SOP-MEM-04 §2"},
    {"action_id": "A-018", "name": "Replace DIMM B2", "p_success": 0.61, "support": 19, "sop": "SOP-MEM-04 §3"},
    {"action_id": "A-052", "name": "Validate / update firmware", "p_success": 0.24, "support": 7, "sop": "SOP-FW-01"}
  ]
}
```

`support` is the number of similar resolved cases behind the score. `p_success` is the calibrated value, not the raw cosine similarity.

## CLM to LLM handoff

The LLM never sees a raw failure alone. It receives the CLM's retrieval results as context and is restricted to the approved action list. The orchestrator (a small service, or Claude Code with MCP during the prototype) runs this sequence on every failure:

1. Clean the log and build state X from the log, system context and prior actions.
2. Call `similar_cases` and `rank_actions` on the CLM.
3. Call `confidence`. If `high`, render the CLM list with a templated reason and stop. No LLM call.
4. If `low`, or the case already has two failed attempts, package the handoff below and call the LLM.
5. Validate the LLM output: every action must be an approved `action_id`, every citation must be among the retrieved SOP chunks or cases. Reject and retry once if not.
6. Render the list, tag each item with its `source` (CLM or LLM), and log it.

**Handoff payload (what the LLM receives)**

```json
{
  "task": "Rank the allowed actions for this failure. Cite only the provided evidence.",
  "state": {
    "failure_code": "DIMM_INIT_FAIL", "channel": "B", "test_stage": "System Test",
    "firmware": "4.5", "platform": "<platform>",
    "tried": [{"action_id": "A-017", "outcome": "not_fixed"}]
  },
  "clm_ranking": [{"action_id": "A-018", "p_success": 0.61}, {"action_id": "A-052", "p_success": 0.24}],
  "similar_cases": [{"case_id": "C-31877", "similarity": 0.78, "fix": "A-052", "note": "..."}],
  "sop_chunks": [{"id": "SOP-MEM-04 §3", "text": "..."}, {"id": "SOP-FW-01", "text": "..."}],
  "allowed_actions": ["A-018", "A-052", "A-061"],
  "output_schema": {"actions": [{"action_id": "", "rank": 0, "reason": "", "cites": [""]}], "escalate": false}
}
```

The LLM's job is to reorder, explain and cite within those bounds, or to recommend escalation. It cannot introduce an action the taxonomy doesn't contain.

## What the technician sees

One panel beside the MTT dashboard: the failure at the top, three ranked actions, and outcome buttons on the current action. The technician never sees a model name or a raw score, only an action, its evidence and a link to the SOP.

&#91;embedded content: technician panel mockup · fast-path state\]

**Behavior**

- Only action 1 has outcome buttons. Marking it *Not fixed* collapses it into the "tried" line, reranks, and the next action becomes active.
- The badge in the corner shows which path produced the list. On the LLM path it reads "Reviewed with evidence" and each action gains a one-sentence reason with its citation.
- The header shows whether anyone else has the same serial open, so two technicians don't work the same unit.
- *Escalate* pre-fills the Jira ticket with the failure, every action tried and its outcome.
- Every button press writes one row to the case store. There is no separate documentation step.

## Feedback loop and deployment

Every outcome the technician records writes one row back to the case store, and the CLM retrains from that store on a schedule. This is the loop the deck calls traceability.

- **On each outcome:** the panel writes `action_id`, `source`, `outcome`, `retest_result` and `time_min` to the case. If not fixed, the orchestrator reruns the ranking with the new state.
- **On escalation:** the LLM drafts the Jira ticket from the full action history. The engineering fix, once documented, is pulled back as a new positive pair.
- **On a schedule:** retrain the CLM, rerun the replay evaluation, and promote the new model only if it beats the current one.
- **Visibility:** because the panel writes to one store, two technicians opening the same serial see the same case and its history, which addresses the duplicated-effort problem in the test room.

**Where each component runs (pilot)**

| Component | Pilot home | Notes |
| --- | --- | --- |
| Case store and ingestion jobs | Databricks lakehouse (POC) on Azure | Enterprise data team owns the pipelines from MongoDB and the data lake |
| LLM extraction of notes | Databricks job calling the LLM | Batch, nightly; review queue in a simple table |
| CLM training | Databricks GPU job or a local workstation | Fine-tune a pretrained encoder; log runs with MLflow |
| CLM service | Container on Azure, or Databricks model serving | Also registered as an MCP server for the Claude Code prototype |
| Orchestrator and LLM | Claude Code + MCP during prototyping; Microsoft Foundry or Claude API for pilot | Governance layer decides which LLM and where data may go |
| Technician panel | Web page next to the MTT dashboard | Reads from the orchestrator, writes outcomes to the case store |

The prototype needs only the CLM service, a notebook with a few hundred cases and Claude Code. The rest can be stubbed until the Phase 2 gate is met.
