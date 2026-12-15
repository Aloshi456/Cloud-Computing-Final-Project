"""Closed-loop simulation: failures arrive, technicians work them with CHIP, outcomes flow back.

The world (``world.py``) decides what is really wrong with each unit and what a retest says.
CHIP never sees that truth: it sees the case as the tester reports it and the outcomes the
technician records, exactly as on a real bench.  The simulation then scores both what was
recorded and what really happened (false credit, units that come back, escalations).

    history   ``history_days`` of cases worked without CHIP (technicians' habits only),
              written straight to the store; then CHIP's heads are trained on them
    loop      each simulated day: failures arrive over two shifts, each is triaged by CHIP
              and worked by a technician; falsely fixed units come back days later; every
              ``retrain_every`` days the heads are retrained and promoted only if no worse;
              most escalated cases are resolved by an engineer a few days later, and that
              fix is recorded so the next retrain can learn from it
    report    week by week and by segment (bad batch, new firmware, new failure code,
              returns, messy logs)

The same loop drives CHIP in this process (``LocalBench``) or a deployed ``chip serve``
over its REST API (``HttpBench``), so a local run and an Azure run are scored the same way.
"""
from __future__ import annotations

import heapq
import json
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

from .synth import ACTIONS, MAX_ATTEMPTS, taxonomy
from .world import Truth, WorldConfig, arrivals_today, batch_today, habit_order, new_failure, retest

SIM_START = datetime(2026, 12, 1, 6, 0, 0)
SEGMENTS = ("batch", "new_firmware", "new_code", "return", "second_fault", "intermittent", "log_v2", "truncated")


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------------------- benches
class DirectBench:
    """No CHIP: write cases and outcomes straight to the store (the history before CHIP)."""
    uses_chip = False

    def __init__(self, store):
        self.store = store

    def open(self, failure: dict) -> str:
        cid = self.store.next_case_id()
        return self.store.open_case(cid, **failure)

    def triage(self, case_id: str) -> dict | None:
        return None

    def record(self, case_id, action_id, outcome, source, time_min, at: datetime) -> dict:
        self.store.record_action(case_id, action_id, source or "technician", outcome, time_min=time_min,
                                 parts=ACTIONS[action_id][3], at=_iso(at))
        return {"case_closed": outcome == "fixed", "next": None}

    def escalate(self, case_id: str, at: datetime) -> None:
        self.store.escalate(case_id, at=_iso(at))

    def resolve(self, case_id: str, action_id: str, at: datetime) -> None:
        self.store.resolve_escalation(case_id, action_id, parts=ACTIONS[action_id][3], at=_iso(at))


class LocalBench:
    """CHIP in this process: the orchestrator over a runtime's store."""
    uses_chip = True

    def __init__(self, runtime):
        self.rt = runtime

    def open(self, failure: dict) -> str:
        store = self.rt.store
        return store.open_case(store.next_case_id(), **failure)

    def triage(self, case_id: str) -> dict:
        return self.rt.orchestrator.triage(case_id)

    def record(self, case_id, action_id, outcome, source, time_min, at: datetime) -> dict:
        return self.rt.orchestrator.record_outcome(case_id, action_id, outcome, source=source,
                                                   time_min=time_min, parts=ACTIONS[action_id][3], at=_iso(at))

    def escalate(self, case_id: str, at: datetime) -> None:
        self.rt.orchestrator.escalate(case_id, at=_iso(at))

    def resolve(self, case_id: str, action_id: str, at: datetime) -> None:
        self.rt.orchestrator.resolve_escalation(case_id, action_id, parts=ACTIONS[action_id][3], at=_iso(at))


class HttpBench:
    """A deployed ``chip serve`` over REST.  The server keeps its own clock and store.

    Retries connection errors and 5xx answers with backoff, so a scaled-to-zero app has
    time to start, and keeps every call's latency for the report.
    """
    uses_chip = True

    def __init__(self, base_url: str, api_key: str = "", timeout: float = 120.0, retries: int = 6, session=None):
        import requests
        self.base = base_url.rstrip("/")
        self.http = session or requests.Session()
        if api_key:
            self.http.headers["authorization"] = f"Bearer {api_key}"
        self.timeout, self.retries = timeout, retries
        # starlette's TestClient (tests drive the app in-process) rejects a per-request timeout
        self.in_process = type(self.http).__name__ == "TestClient"
        self.latency: dict[str, list[float]] = {}

    def _post(self, path: str, body: dict) -> dict:
        import requests
        wait = 2.0
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                r = self.http.post(self.base + path, json=body,
                                   **({} if self.in_process else {"timeout": self.timeout}))
            except requests.RequestException:
                if attempt == self.retries:
                    raise
            else:
                if r.status_code < 500 or attempt == self.retries:
                    self.latency.setdefault(path, []).append(time.perf_counter() - t0)
                    if r.status_code >= 400:
                        raise RuntimeError(f"POST {path} -> {r.status_code}: {r.text[:300]}")
                    return r.json()
            time.sleep(wait)
            wait = min(wait * 2, 30.0)
        raise RuntimeError("unreachable")

    def open(self, failure: dict) -> str:
        body = {k: v for k, v in failure.items() if k != "opened_at"}
        return self._post("/v1/cases", body)["case_id"]

    def triage(self, case_id: str) -> dict:
        return self._post("/v1/triage", {"case_id": case_id})

    def record(self, case_id, action_id, outcome, source, time_min, at: datetime) -> dict:
        return self._post("/v1/outcome", {"case_id": case_id, "action_id": action_id, "outcome": outcome,
                                          "source": source, "time_min": time_min,
                                          "parts": ACTIONS[action_id][3]})

    def escalate(self, case_id: str, at: datetime) -> None:
        self._post("/v1/escalate", {"case_id": case_id})

    def resolve(self, case_id: str, action_id: str, at: datetime) -> None:
        self._post("/v1/resolve", {"case_id": case_id, "action_id": action_id, "parts": ACTIONS[action_id][3]})

    def latency_report(self) -> dict:
        def q(xs, f):
            xs = sorted(xs)
            return round(xs[min(len(xs) - 1, int(f * len(xs)))], 3)
        return {p: {"n": len(xs), "p50_s": q(xs, 0.5), "p95_s": q(xs, 0.95), "max_s": round(max(xs), 3)}
                for p, xs in self.latency.items() if xs}


# ---------------------------------------------------------------------------- one case
@dataclass
class CaseRecord:
    case_id: str
    day: int
    family: str
    true_fix: str
    tags: list[str]
    path: str | None = None            # CHIP's first panel: clm (fast path), clm_unreviewed, llm
    confidence: str | None = None
    chip_top1: bool | None = None      # CHIP's first suggestion was the true fix
    chip_top3: bool | None = None
    followed_chip: bool = False
    attempts: int = 0
    recorded_fixed: bool = False       # the store says fixed
    real_fixed: bool = False           # the unit really is fixed
    first_action_real: bool = False
    mislabeled: bool = False
    escalated: bool = False
    minutes: float = 0.0
    came_back: bool = False            # a later case for the same unit arrived
    engineer_resolved: bool = False    # escalated, then an engineer recorded the true fix


def work_case(bench, rng: random.Random, cfg: WorldConfig, truth: Truth, case_id: str, day: int,
              at: datetime) -> tuple[CaseRecord, str, datetime]:
    """The technician works one case to the end.  -> (record, retest verdict, time it closed)."""
    rec = CaseRecord(case_id, day, truth.family, truth.fix, list(truth.tags))
    panel = bench.triage(case_id) if bench.uses_chip else None
    if panel is not None:
        top = [a["action_id"] for a in panel["actions"]]
        rec.path, rec.confidence = panel["path"], panel["confidence"]
        rec.chip_top1, rec.chip_top3 = bool(top) and top[0] == truth.fix, truth.fix in top[:3]
    rec.followed_chip = panel is not None and rng.random() < cfg.p_follow_chip
    habit = habit_order(rng, truth)
    done: set[str] = set()                 # what was physically done and what was recorded
    verdict = "fail"
    for _ in range(MAX_ATTEMPTS):
        choice, source = None, "technician"
        if rec.followed_chip and panel and panel.get("actions"):
            choice = next((a["action_id"] for a in panel["actions"] if a["action_id"] not in done), None)
            source = None                  # the orchestrator credits whoever proposed it
        if choice is None:
            choice, source = next((a for a in habit if a not in done), None), "technician"
        if choice is None:
            break
        minutes = max(2.0, round(rng.gauss(ACTIONS[choice][2], ACTIONS[choice][2] * 0.25), 1))
        at += timedelta(minutes=minutes + rng.uniform(2, 15))
        rec.minutes += minutes
        rec.attempts += 1
        verdict = retest(rng, cfg, truth, choice)
        passed = verdict != "fail"
        recorded = choice
        if passed and rng.random() < cfg.p_mislabel:          # the wrong button on the outcome form
            wrong = [a for a in truth.family_actions if a != choice and a not in done]
            if wrong:
                recorded, rec.mislabeled, source = rng.choice(wrong), True, "technician"
        done |= {choice, recorded}
        res = bench.record(case_id, recorded, "fixed" if passed else "not_fixed", source, minutes, at)
        if rec.attempts == 1:
            rec.first_action_real = verdict == "real"
        if passed:
            rec.recorded_fixed, rec.real_fixed = True, verdict == "real"
            return rec, verdict, at
        panel = res.get("next") if bench.uses_chip else None
    at += timedelta(minutes=5)
    bench.escalate(case_id, at)
    rec.escalated = True
    return rec, "fail", at


# ---------------------------------------------------------------------------- the loop
@dataclass
class _Event:
    at: datetime
    seq: int
    kw: dict = field(compare=False)
    origin: str | None = field(default=None, compare=False)

    def __lt__(self, other):
        return (self.at, self.seq) < (other.at, other.seq)


def run_days(bench, cfg: WorldConfig, rng: random.Random, first_day: int, last_day: int,
             start: datetime = SIM_START, on_day_end=None, log=print) -> list[CaseRecord]:
    """Simulate days ``first_day`` .. ``last_day - 1`` (day 0 = ``start``) on ``bench``."""
    queue: list[_Event] = []
    seq = 0
    records: dict[str, CaseRecord] = {}
    # Engineers draw from their own stream, so switching them on or off leaves the failures unchanged.
    eng_rng = random.Random(f"engineer {rng.random()!r}")

    def push(at: datetime, kw: dict, origin: str | None = None) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(queue, _Event(at, seq, kw, origin))

    for day in range(first_day, last_day):
        day0 = start + timedelta(days=day)
        for _ in range(arrivals_today(rng, cfg, day, start)):
            push(day0 + timedelta(hours=rng.uniform(0, 16)), {})          # 06:00 to 22:00, two shifts
        b = cfg.batch
        for _ in range(batch_today(rng, cfg, day)):
            push(day0 + timedelta(hours=rng.uniform(0, 16)),
                 {"family": b.family, "fix": b.fix, "platform": b.platform, "tags": ("batch",)})
        day_end = day0 + timedelta(days=1)
        n_today = 0
        while queue and queue[0].at < day_end:
            ev = heapq.heappop(queue)
            if "_resolve" in ev.kw:                        # an engineer closes out an escalation
                cid, fix = ev.kw["_resolve"]
                bench.resolve(cid, fix, ev.at)
                records[cid].engineer_resolved = True
                continue
            f = new_failure(rng, cfg, day, ev.at, **ev.kw)
            truth: Truth = f.pop("_truth")
            cid = bench.open(f)
            if ev.origin in records:
                records[ev.origin].came_back = True
            rec, verdict, closed = work_case(bench, rng, cfg, truth, cid, day, ev.at)
            records[cid] = rec
            n_today += 1
            if rec.escalated and eng_rng.random() < cfg.p_engineer_resolves:
                push(closed + timedelta(days=eng_rng.uniform(*cfg.engineer_days)),
                     {"_resolve": (cid, truth.fix)})
            unit = {"platform": f["platform"], "firmware": f["firmware"], "serial": f["serial"]}
            if verdict == "real" and truth.second:
                code, fix = truth.second
                push(closed + timedelta(minutes=10), {**unit, "family": code, "fix": fix, "tags": ("second_fault",)})
            elif verdict == "false" and rng.random() < cfg.p_return:
                back = closed + timedelta(days=rng.uniform(*cfg.return_days))
                push(back, {**unit, "family": truth.family, "fix": truth.fix, "slot": f["slot"],
                            "intermittent": truth.intermittent, "tags": ("return",)}, origin=cid)
        if on_day_end:
            on_day_end(day, n_today)
    return list(records.values())


# ---------------------------------------------------------------------------- report
def _metrics(recs: list[CaseRecord]) -> dict:
    if not recs:
        return {"n": 0}
    chip = [r for r in recs if r.chip_top1 is not None]
    fast = [r for r in chip if r.path == "clm"]
    rate = lambda xs, f: round(sum(map(f, xs)) / len(xs), 3) if xs else None  # noqa: E731
    return {
        "n": len(recs),
        "chip_top1": rate(chip, lambda r: r.chip_top1),
        "chip_top3": rate(chip, lambda r: r.chip_top3),
        "fast_path": rate(chip, lambda r: r.path == "clm"),
        "fast_path_top1": rate(fast, lambda r: r.chip_top1),
        "first_action_real": rate(recs, lambda r: r.first_action_real),
        "recorded_fixed": rate(recs, lambda r: r.recorded_fixed),
        "real_fixed": rate(recs, lambda r: r.real_fixed),
        "false_credit": rate(recs, lambda r: r.recorded_fixed and not r.real_fixed),
        "escalated": rate(recs, lambda r: r.escalated),
        "engineer_resolved": rate(recs, lambda r: r.engineer_resolved),
        "came_back": rate(recs, lambda r: r.came_back),
        "mean_actions": round(mean(r.attempts for r in recs), 2),
        "mean_minutes": round(mean(r.minutes for r in recs), 1),
    }


def summarize(records: list[CaseRecord]) -> dict:
    weeks: dict[int, list[CaseRecord]] = {}
    for r in records:
        weeks.setdefault(r.day // 7, []).append(r)
    segs = {s: [r for r in records if s in r.tags] for s in SEGMENTS}
    return {"overall": _metrics(records),
            "by_week": {f"week {w + 1}": _metrics(rs) for w, rs in sorted(weeks.items())},
            "by_segment": {s: _metrics(rs) for s, rs in segs.items() if rs},
            "segment_by_week": {s: {f"week {w + 1}": _metrics([r for r in rs if r.day // 7 == w])
                                    for w in sorted({r.day // 7 for r in rs})}
                                for s, rs in segs.items() if s in ("new_firmware", "new_code", "batch") and rs}}


COLUMNS = [("n", "cases", "{:>6}"), ("chip_top1", "CHIP top-1", "{:>10}"), ("fast_path", "fast path", "{:>9}"),
           ("fast_path_top1", "fast top-1", "{:>10}"), ("real_fixed", "really fixed", "{:>12}"),
           ("false_credit", "false credit", "{:>12}"), ("escalated", "escalated", "{:>9}"),
           ("came_back", "came back", "{:>9}"), ("mean_actions", "actions", "{:>7}")]


def _table(rows: dict[str, dict]) -> list[str]:
    head = f"{'':<14}" + " ".join(fmt.format(label) for _, label, fmt in COLUMNS)
    out = [head]
    for name, m in rows.items():
        cells = []
        for key, _, fmt in COLUMNS:
            v = m.get(key)
            pct = isinstance(v, float) and key != "mean_actions"
            cells.append(fmt.format("-" if v is None else (f"{v:.0%}" if pct else v)))
        out.append(f"{name:<14}" + " ".join(cells))
    return out


def format_report(report: dict) -> str:
    s = report["summary"]
    lines = ["CLOSED-LOOP SIMULATION  (SYNTHETIC world from chip.world; not real failures)",
             f"{report['days']} days from {report['start']}, world '{report['world']}', seed {report['seed']}, "
             f"bench {report['bench']}", ""]
    lines += _table({"all": s["overall"], **s["by_week"]})
    lines += ["", "by segment"] + _table(s["by_segment"])
    for seg, weeks in s.get("segment_by_week", {}).items():
        lines += ["", f"{seg} by week"] + _table(weeks)
    if report.get("retrains"):
        lines += ["", "retrains (validation top-1 of the heads: new vs live)"]
        for r in report["retrains"]:
            v = r["val_top1"]
            f = lambda x: "none" if x is None else f"{x:.3f}"  # noqa: E731
            lines.append(f"  after day {r['day']:>3}: new {f(v['new'])} live {f(v['live'])} -> "
                         f"{'promoted' if r['promoted'] else 'kept live model'}")
    if report.get("latency"):
        lines += ["", "REST latency (seconds)"]
        lines += [f"  {p:<14} n={m['n']:<5} p50 {m['p50_s']}  p95 {m['p95_s']}  max {m['max_s']}"
                  for p, m in report["latency"].items()]
    lines += ["", "CHIP top-1 = CHIP's first suggestion was the true fix.  really fixed = the unit is really "
                  "fixed, not only recorded as fixed.  false credit = recorded fixed, but it was not."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- entry points
def world_config(name: str | WorldConfig) -> WorldConfig:
    if isinstance(name, WorldConfig):
        return name
    if name == "simple":
        return WorldConfig.simple()
    if name == "realistic":
        return WorldConfig()
    raise ValueError(f"unknown world {name!r}; expected realistic or simple")


def world_label(cfg: WorldConfig) -> str:
    """'realistic', 'simple', or the nearer one with what differs, e.g. 'realistic, p_engineer_resolves=0'."""
    best = None
    for name, base in (("realistic", WorldConfig()), ("simple", WorldConfig.simple())):
        diff = [f"{k}={v}" for k, v in asdict(cfg).items() if v != asdict(base)[k] and k != "cases_per_day"]
        if best is None or len(diff) < len(best[1]):
            best = (name, diff)
    return ", ".join([best[0], *best[1]])


def run_local(settings, world: str | WorldConfig = "realistic", days: int = 28, history_days: int = 30,
              cases_per_day: float = 40, retrain_every: int | None = 7, epochs: int = 60, seed: int = 1,
              encoder=None, log=print) -> dict:
    """Build a fresh store in ``settings.data_dir``, seed the history, then run the loop on CHIP in-process."""
    from dataclasses import replace

    from .encoder import make_encoder
    from .retrain import retrain
    from .runtime import build_runtime, model_signature
    from .service import ClmService
    from .store import CaseStore

    store = CaseStore(settings.db_path)
    if store.counts()["cases"]:
        raise ValueError(f"{settings.db_path} already has cases; simulate into an empty data directory")
    actions, chunks = taxonomy()
    store.put_actions(actions)
    store.put_sop_chunks(chunks)
    cfg = replace(world_config(world), cases_per_day=cases_per_day)
    rng = random.Random(seed)
    encoder = encoder or make_encoder(settings)

    t0 = time.time()
    with store.bulk():
        history = run_days(DirectBench(store), cfg, rng, -history_days, 0, log=log)
    store.close()
    log(f"[simulate] history: {len(history)} cases over {history_days} days without CHIP ({time.time() - t0:.0f} s)")

    retrains = []

    def do_retrain(day: int) -> None:
        r = retrain(settings, encoder=encoder, epochs=epochs, seed=seed, log=lambda *a: None)
        retrains.append({"day": day, **{k: r[k] for k in ("promoted", "val_top1", "cases")}})
        v = r["val_top1"]
        log(f"[simulate] retrain after day {day}: new {v['new']} live {v['live']} -> "
            f"{'promoted' if r['promoted'] else 'kept'}")

    if retrain_every:
        do_retrain(-1)
    rt = build_runtime(settings, encoder=encoder, llm=None)
    bench = LocalBench(rt)

    def day_end(day: int, n: int) -> None:
        log(f"[simulate] day {day + 1}/{days}: {n} cases ({time.time() - t0:.0f} s)")
        if retrain_every and (day + 1) % retrain_every == 0 and day + 1 < days:
            do_retrain(day + 1)
            rt.service = rt.orchestrator.service = ClmService(settings, rt.store, encoder)
            rt._loaded = rt._seen = model_signature(settings)

    records = run_days(bench, cfg, rng, 0, days, on_day_end=day_end, log=log)
    report = {"world": world_label(world_config(world)), "seed": seed, "days": days,
              "start": SIM_START.date().isoformat(),
              "bench": "local", "config": asdict(cfg), "history_cases": len(history),
              "summary": summarize(records), "retrains": retrains,
              "cases": [asdict(r) for r in records]}
    (Path(settings.data_dir) / "sim_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def run_http(url: str, api_key: str = "", world: str | WorldConfig = "realistic", days: int = 3,
             cases_per_day: float = 40, seed: int = 1, session=None, log=print) -> dict:
    """Drive a running ``chip serve`` (local or Azure).  The server's own store and retrain job are used."""
    from dataclasses import replace
    cfg = replace(world_config(world), cases_per_day=cases_per_day)
    bench = HttpBench(url, api_key, session=session)
    t0 = time.time()
    records = run_days(bench, cfg, random.Random(seed), 0, days,
                       on_day_end=lambda d, n: log(f"[simulate] day {d + 1}/{days}: {n} cases "
                                                   f"({time.time() - t0:.0f} s)"), log=log)
    return {"world": world_label(world_config(world)), "seed": seed, "days": days,
            "start": "server clock", "bench": url,
            "config": asdict(cfg), "summary": summarize(records), "latency": bench.latency_report(),
            "cases": [asdict(r) for r in records]}
