"""Command line for the CHIP prototype.

    chip synth            fill an empty case store with synthetic cases
    chip train            train the projection heads, calibrate p_success, tune the gate
    chip retrain          train on a snapshot, promote only if no worse (the scheduled job)
    chip eval             replay evaluation on the newest cases
    chip serve            REST API + MCP over streamable HTTP
    chip mcp              MCP server over stdio
    chip demo             walk fresh synthetic failures through the full loop
    chip export           write a case store as cases.tsv / cases.parquet for Hadoop and Spark
    chip scale-demo       run Job B on Spark and show it ranks like the single-node path
    chip simulate         closed-loop simulation in a realistic world, in-process or against a URL
"""
from __future__ import annotations

import argparse
import json
import random
import sys

from .config import Settings


def _err(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def cmd_synth(args) -> None:
    from .store import CaseStore
    from .synth import generate
    settings = Settings()
    counts = generate(CaseStore(settings.db_path), args.cases, args.seed)
    print(f"[synth] SYNTHETIC data written to {settings.db_path}")
    print(f"[synth] {json.dumps(counts)}")


def cmd_train(args) -> None:
    from .encoder import make_encoder
    from .store import CaseStore
    from .train import train
    settings = Settings()
    out = train(settings, CaseStore(settings.db_path), make_encoder(settings), epochs=args.epochs, seed=args.seed)
    print(f"[train] best epoch {out['best_epoch']}: validation top-1 {out['val_top1']:.3f} "
          f"(before training {out['val_top1_before_training']:.3f}); checkpoint {out['checkpoint']}")


def cmd_retrain(args) -> None:
    from .retrain import retrain
    retrain(epochs=args.epochs, seed=args.seed, tolerance=args.tolerance, force=args.force)


def cmd_eval(args) -> None:
    from .evaluate import evaluate, format_report
    from .runtime import build_runtime
    rt = build_runtime()
    report = evaluate(rt.settings, rt.store, rt.encoder, llm_sample=args.llm_sample,
                      orchestrator=rt.orchestrator)
    print(format_report(report))
    print(f"\n[eval] full report: {rt.settings.eval_path}")


def cmd_serve(args) -> None:
    import uvicorn
    from .api import create_app
    from .runtime import build_runtime
    rt = build_runtime()
    _err(f"[chip] {json.dumps(rt.health())}")
    _err(f"[chip] REST http://{args.host}:{args.port}/v1/...   MCP http://{args.host}:{args.port}/mcp/")
    if rt.settings.api_key:
        _err("[chip] API key required (Authorization: Bearer ...); /health is open")
    elif args.host not in ("127.0.0.1", "localhost", "::1"):
        _err(f"[chip] WARNING: no CHIP_API_KEY set and listening on {args.host}: the API is open to anyone "
             "who can reach this port")
    uvicorn.run(create_app(rt), host=args.host, port=args.port, log_level="warning")


def cmd_mcp(_args) -> None:
    from .mcp_server import build_server
    from .runtime import build_runtime
    rt = build_runtime()
    _err(f"[chip] MCP stdio server ready: {json.dumps(rt.health())}")
    build_server(rt).run("stdio")


def _show(t: dict) -> None:
    f = t["failure"]
    print(f"  {t['case_id']}  {f['failure_code']}  {f['platform']} fw {f['firmware']}  {f['test_stage']}"
          f"  serial {f['serial']}   [{t['badge']}]")
    s = t["signals"]
    print(f"  confidence {t['confidence']}: similarity {s['top_similarity']}, "
          f"agreement {s['neighbor_agreement']}, SOP covered {s['sop_covered']}")
    if t["llm_errors"]:
        print(f"  LLM output not used: {t['llm_errors'][0][:160]}")
    if t["tried"]:
        print("  tried: " + "; ".join(f"{a['name']} ({a['outcome']})" for a in t["tried"]))
    for i, a in enumerate(t["actions"], 1):
        print(f"   {i}. {a['name']}  [{a['action_id']}, {a['source']}]  p_success {a['p_success']}, "
              f"support {a['support']}, {a['sop'] or 'no SOP'}")
        print(f"      {a['reason']}  cites {a['cites']}")
    if t["escalate"]:
        print("  recommendation: ESCALATE")


def cmd_demo(args) -> None:
    from .runtime import build_runtime
    from .synth import new_failure
    rt = build_runtime(llm=None) if args.no_llm else build_runtime()
    if not rt.service.trained:
        raise SystemExit("no trained heads: run `chip synth` and `chip train` first")
    rng = random.Random(args.seed)
    picked: dict[str, dict] = {}
    for _ in range(200):                       # find one high- and one low-confidence fresh failure
        f = new_failure(rng)
        conf = rt.service.rank_actions({**f, "tried": []})["confidence"]
        picked.setdefault(conf, f)
        if len(picked) == 2:
            break
    print("DEMO on fresh SYNTHETIC failures. The hidden fix is used only to simulate the retest.\n")
    for conf in ("high", "low"):
        f = picked.get(conf)
        if f is None:
            print(f"(no {conf}-confidence failure found in 200 draws)\n")
            continue
        truth = f.pop("_truth")
        f.pop("opened_at")
        case_id = rt.open_case(**f)
        print(f"=== {conf}-confidence case (hidden fix: {truth['fix']}) ===")
        t = rt.orchestrator.triage(case_id)
        for _ in range(4):
            _show(t)
            if t["escalate"] or not t["actions"]:
                print(f"  -> escalated: {rt.orchestrator.escalate(case_id)['jira_draft']['summary']}")
                break
            top = t["actions"][0]
            outcome = "fixed" if top["action_id"] == truth["fix"] else "not_fixed"
            res = rt.orchestrator.record_outcome(case_id, top["action_id"], outcome, time_min=10)
            print(f"  -> technician tried {top['name']}: {outcome} "
                  f"(row {res['recorded']['action_seq']}, source {res['recorded']['source']})")
            if res["case_closed"]:
                break
            t = res["next"]
        else:
            print(f"  -> escalated after 4 attempts: {rt.orchestrator.escalate(case_id)['jira_draft']['summary']}")
        c = rt.store.get_case(case_id)
        print(f"  case store: {len(c['attempts'])} rows, final_disposition {c['final_disposition']}\n")


def cmd_export(args) -> None:
    from .scale.export import export
    settings = Settings()
    export(args.db or settings.db_path, args.out)


def cmd_scale_demo(args) -> None:
    from .scale.demo import run
    out = run(args.workers, args.cases)
    if not out["replay"].get("matches_eval_report") or out["shown_same"] != out["shown"]:
        raise SystemExit("chip: the Spark path did not reproduce the single-node ranking")


def cmd_simulate(args) -> None:
    import os
    from pathlib import Path

    from dataclasses import replace

    from .simulate import format_report, run_http, run_local, world_config
    world = world_config(args.world)
    if args.engineer_resolves is not None:
        world = replace(world, p_engineer_resolves=args.engineer_resolves)
    if args.url:
        report = run_http(args.url, args.api_key or os.environ.get("CHIP_API_KEY", ""), world, args.days,
                          args.per_day, args.seed)
        print(format_report(report))
        out = Path(args.report or "sim_report_http.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\n[simulate] full report with every case: {out}")
        return
    else:
        if not args.data_dir:
            raise ValueError("give --data-dir (a new, empty directory) for an in-process run, or --url")
        kw = {"data_dir": Path(args.data_dir)}
        if args.encoder:
            kw["encoder_backend"] = args.encoder
        settings = Settings(**kw)
        report = run_local(settings, world, args.days, args.history_days, args.per_day,
                           args.retrain_every or None, args.epochs, args.seed)
        out = settings.data_dir / "sim_report.json"
    print(format_report(report))
    print(f"\n[simulate] full report with every case: {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="chip", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("synth"); p.add_argument("--cases", type=int, default=600)
    p.add_argument("--seed", type=int, default=7); p.set_defaults(fn=cmd_synth)
    p = sub.add_parser("train"); p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0); p.set_defaults(fn=cmd_train)
    p = sub.add_parser("retrain"); p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tolerance", type=float, default=0.0,
                   help="promote if the new validation top-1 is at least the live one minus this")
    p.add_argument("--force", action="store_true", help="promote even if the new heads score worse")
    p.set_defaults(fn=cmd_retrain)
    p = sub.add_parser("eval")
    p.add_argument("--llm-sample", type=int, default=0,
                   help="also run the LLM handoff on this many low-confidence test queries")
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("serve"); p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8710); p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("mcp"); p.set_defaults(fn=cmd_mcp)
    p = sub.add_parser("demo"); p.add_argument("--seed", type=int, default=11)
    p.add_argument("--no-llm", action="store_true"); p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("export"); p.add_argument("--out", required=True)
    p.add_argument("--db", default=None, help="case store to export (default: CHIP_DATA_DIR's)")
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("scale-demo"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cases", type=int, default=3); p.set_defaults(fn=cmd_scale_demo)
    p = sub.add_parser("simulate", help="closed-loop simulation (synthetic world)")
    p.add_argument("--data-dir", help="new, empty directory for the simulated store and models (in-process run)")
    p.add_argument("--url", help="drive a running chip serve instead, e.g. https://<app>.azurecontainerapps.io")
    p.add_argument("--api-key", default="", help="for --url; default: CHIP_API_KEY")
    p.add_argument("--world", choices=["realistic", "simple"], default="realistic")
    p.add_argument("--days", type=int, default=28)
    p.add_argument("--history-days", type=int, default=30, help="days of cases worked without CHIP first")
    p.add_argument("--per-day", type=float, default=40, help="failures per weekday")
    p.add_argument("--retrain-every", type=int, default=7, help="days between retrains; 0 turns it off")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--encoder", choices=["local", "hash", "openai"], help="default: CHIP_ENCODER")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--engineer-resolves", type=float, default=None, metavar="P",
                   help="share of escalated cases an engineer later resolves (default: the world's; 0 = never)")
    p.add_argument("--report", help="where --url runs write their JSON report")
    p.set_defaults(fn=cmd_simulate)
    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except ValueError as e:
        raise SystemExit(f"chip: {e}") from e


if __name__ == "__main__":
    main()
