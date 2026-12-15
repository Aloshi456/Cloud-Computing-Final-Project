"""A more realistic failure world for simulation.  EVERYTHING HERE IS FAKE.

``synth.py`` keeps the world simple: each failure has one cause, the cause has one fix, the
fix always works, a retest never lies and nothing changes over time.  This module keeps
synth's failure families, actions and log lines, and adds what a real repair bench sees:

* intermittent faults ("no fault found"): the retest passes whatever was done, so the
  wrong action gets the credit and the unit comes back later;
* temporary fixes: a reseat makes the retest pass when the part really needs replacing;
  the unit comes back within days;
* second faults: fixing the first fault uncovers another, which fails the retest under a
  new failure code;
* a bad part batch: one cause spikes on one platform for a window of days;
* drift: a new firmware release brings its own cause, and later a failure code nobody has
  seen before appears;
* technicians who sometimes ignore CHIP, and who sometimes press the wrong action when
  recording a fix;
* messy logs: a second log format from a new tester, and truncated logs.

Every failure carries its hidden truth (``Truth``), so a simulation can score what really
happened as well as what was recorded.  ``WorldConfig.simple()`` turns all of it off.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from .synth import (_BENIGN_WARN, _INFO, _SLOTS, ACTIONS, FAMILIES, FIRMWARE, PLATFORMS, Cause, Family,
                    _fill, _firmware)

# A reseat can make the retest pass when the part really needs replacing: true fix -> look-alike.
TEMPORARY_FIX = {"A-018": "A-017", "A-022": "A-021", "A-032": "A-031", "A-042": "A-041",
                 "A-062": "A-061", "A-073": "A-072", "A-074": "A-071", "A-035": "A-034"}

NEW_FIRMWARE = "5.1"
# The release brings a NIC firmware incompatibility with symptoms no earlier case shows.
DRIFT_CAUSE = ("NIC_LINK_DOWN", Cause("A-054", 9.0, [
    "{slot} NVM 3.{n} rejected by driver: unsupported device configuration",
    "{slot} firmware recovery mode entered after link reset"]))
# A failure code that appears mid-run; its causes reuse existing approved actions.
NEW_FAMILY = Family("PCIE_AER_STORM", "gpu", "PCIe AER error storm behind {slot}", ["System Test", "Burn-In"], [
    Cause("A-073", 3.0, ["Correctable AER errors on {slot} root port exceed 1{n}00/s",
                         "Receiver error mask saturated on {slot} upstream port"]),
    Cause("A-052", 2.0, ["Gen5 equalization phase 3 timeout on {slot}",
                         "BIOS PCIe ASPM setting conflicts with {slot} retimer"]),
    Cause("A-072", 1.0, ["{slot} riser sideband reset asserted during link training",
                         "Riser for {slot} reports intermittent presence"]),
])
FAMILY_BY_CODE = {f.code: f for f in FAMILIES + [NEW_FAMILY]}


@dataclass
class BatchEvent:
    """A bad batch of one part: extra failures of one cause on one platform for some days."""
    family: str = "PSU_FAULT"
    fix: str = "A-022"
    platform: str = "Atlas-G5"
    start_day: float = 8
    end_day: float = 15
    extra_per_day: float = 6.0


@dataclass
class WorldConfig:
    cases_per_day: float = 40.0
    weekend_factor: float = 0.4          # Saturday and Sunday run a skeleton shift
    p_intermittent: float = 0.06         # the fault comes and goes
    p_intermittent_pass: float = 0.5     # ...so any retest passes with this chance
    p_temporary: float = 0.3             # a reseat passes when the true fix is the matching replace
    p_second_fault: float = 0.05         # fixing the fault uncovers a second one
    p_return: float = 0.85               # a falsely "fixed" unit comes back...
    return_days: tuple[float, float] = (1.0, 10.0)   # ...this many days later
    p_follow_chip: float = 0.8           # the technician takes CHIP's first untried suggestion
    p_mislabel: float = 0.03             # a passing retest is recorded against the wrong action
    p_truncated: float = 0.04            # the tester cut the log off after the headline
    log_v2_day: float | None = 12        # a new tester with another log format arrives...
    p_log_v2: float = 0.5                # ...and writes this share of logs from then on
    batch: BatchEvent | None = field(default_factory=BatchEvent)
    drift_day: float | None = 15         # firmware 5.1 ships
    p_new_firmware: float = 0.3          # share of units on 5.1 after it ships
    new_code_day: float | None = 20      # PCIE_AER_STORM appears
    p_new_code: float = 0.04             # share of failures with the new code after that
    p_engineer_resolves: float = 0.8     # an engineer finds the true fix for an escalated case...
    engineer_days: tuple[float, float] = (0.5, 3.0)  # ...this many days after the escalation

    @classmethod
    def simple(cls, **kw) -> "WorldConfig":
        """synth.py's world: every realistic effect off, technicians always follow CHIP."""
        base = cls(p_intermittent=0, p_temporary=0, p_second_fault=0, p_return=0, p_follow_chip=1.0,
                   p_mislabel=0, p_truncated=0, log_v2_day=None, batch=None, drift_day=None, new_code_day=None,
                   p_engineer_resolves=0)
        return replace(base, **kw)


@dataclass
class Truth:
    """What really happened to a unit.  Never stored in the case store."""
    family: str
    fix: str                              # the one action that really fixes it
    family_actions: list[str]             # the family's usual order, most common cause first
    intermittent: bool = False
    second: tuple[str, str] | None = None  # (failure code, fix) uncovered once this is fixed
    tags: tuple[str, ...] = ()            # batch / new_firmware / new_code / return / second_fault


def arrivals_today(rng: random.Random, cfg: WorldConfig, day: int, start: datetime) -> int:
    weekend = (start + timedelta(days=day)).weekday() >= 5
    lam = cfg.cases_per_day * (cfg.weekend_factor if weekend else 1.0)
    return _poisson(rng, lam)


def batch_today(rng: random.Random, cfg: WorldConfig, day: int) -> int:
    b = cfg.batch
    if b is None or not b.start_day <= day < b.end_day:
        return 0
    return _poisson(rng, b.extra_per_day)


def _poisson(rng: random.Random, lam: float) -> int:
    # Knuth's method for the tens of cases a day simulated; a normal approximation above that
    if lam <= 0:
        return 0
    if lam > 60:
        return max(0, round(rng.gauss(lam, lam ** 0.5)))
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _causes(fam: Family, ctx: dict, cfg: WorldConfig, day: float) -> list[Cause]:
    causes = list(fam.causes)
    if cfg.drift_day is not None and day >= cfg.drift_day and ctx["firmware"] == NEW_FIRMWARE \
            and fam.code == DRIFT_CAUSE[0]:
        causes.append(DRIFT_CAUSE[1])
    return causes


def _weight(c: Cause, ctx: dict) -> float:
    w = c.weight
    for (key, value), mult in c.boost.items():
        if ctx.get(key) == value:
            w *= mult
    return w


def new_failure(rng: random.Random, cfg: WorldConfig, day: float, when: datetime, *,
                family: str | None = None, fix: str | None = None, platform: str | None = None,
                firmware: str | None = None, serial: str | None = None, slot: str | None = None,
                intermittent: bool | None = None, tags: tuple[str, ...] = ()) -> dict:
    """One failure as the tester reports it, with its hidden truth under ``_truth``.

    The keyword arguments pin parts of it: a returning unit keeps its serial and its cause,
    a batch failure its family, platform and fix.
    """
    tags = tuple(tags)
    if family is None:
        if cfg.new_code_day is not None and day >= cfg.new_code_day and rng.random() < cfg.p_new_code:
            family = NEW_FAMILY.code
        else:
            family = rng.choice(FAMILIES).code
    fam = FAMILY_BY_CODE[family]
    if fam is NEW_FAMILY and "new_code" not in tags:
        tags += ("new_code",)
    platform = platform or rng.choice(PLATFORMS)
    if firmware is None:
        new_fw = cfg.drift_day is not None and day >= cfg.drift_day and rng.random() < cfg.p_new_firmware
        firmware = NEW_FIRMWARE if new_fw else _firmware(rng, 1.0)
    if firmware == NEW_FIRMWARE and "new_firmware" not in tags:
        tags += ("new_firmware",)
    ctx = {"platform": platform, "firmware": firmware}
    causes = _causes(fam, ctx, cfg, day)
    cause = next((c for c in causes if c.fix == fix), None) if fix else None
    if cause is None:
        cause = rng.choices(causes, [_weight(c, ctx) for c in causes])[0]
    if intermittent is None:
        intermittent = rng.random() < cfg.p_intermittent
    second = None
    if rng.random() < cfg.p_second_fault and "second_fault" not in tags:     # never a chain
        other = rng.choice([f for f in FAMILIES if f.code != fam.code])
        c2 = rng.choices(other.causes, [_weight(c, ctx) for c in other.causes])[0]
        second = (other.code, c2.fix)
    slot = slot or rng.choice(_SLOTS[fam.kind])
    serial = serial or f"SN{rng.randint(10_000_000, 99_999_999)}"
    stage = rng.choice(fam.stages)

    shown = cause if rng.random() < 0.85 else None          # the log carries a symptom line at all
    if shown is not None and rng.random() >= 0.85:          # ...but sometimes the wrong one
        others = [c for c in causes if c is not cause]
        shown = rng.choice(others) if others else cause
    v2 = cfg.log_v2_day is not None and day >= cfg.log_v2_day and rng.random() < cfg.p_log_v2
    truncated = rng.random() < cfg.p_truncated
    tags += (("log_v2",) if v2 else ()) + (("truncated",) if truncated else ())
    if intermittent:
        tags += ("intermittent",)
    log_text = _log(rng, when, fam, slot, shown, serial, platform, firmware, stage, v2, truncated)
    family_actions = list(dict.fromkeys(c.fix for c in sorted(fam.causes, key=lambda c: -c.weight)))

    return {"serial": serial, "platform": platform, "firmware": firmware, "test_stage": stage,
            "failure_code": fam.code, "log_text": log_text, "slot": slot,
            "opened_at": when.strftime("%Y-%m-%dT%H:%M:%S"),
            "_truth": Truth(fam.code, cause.fix, family_actions, intermittent, second, tags)}


def _log(rng, when, fam, slot, shown, serial, platform, firmware, stage, v2: bool, truncated: bool) -> str:
    clock = when
    out: list[str] = []

    def line(level: str, msg: str) -> None:
        nonlocal clock
        clock += timedelta(seconds=rng.randint(1, 20))
        if v2:   # the new tester: millisecond stamps, short level tags, a component prefix
            short = {"INFO": "<I>", "WARN": "<W>", "ERROR": "<E>", "FAIL": "<F>"}[level]
            out.append(f"{clock:%Y-%m-%d %H:%M:%S}.{rng.randint(0, 999):03d} {short} mtt2: {msg}")
        else:
            out.append(f"[{clock:%Y-%m-%d %H:%M:%S}] {level:<5} {msg}")

    line("INFO", f"MTT run {rng.randint(10000, 99999)} start serial={serial} platform={platform} "
                 f"fw={firmware} stage={stage}")
    for m in rng.sample(_INFO, rng.randint(2, 4)):
        line("INFO", m)
    if rng.random() < 0.5:
        line("WARN", rng.choice(_BENIGN_WARN))
    line("ERROR", _fill(fam.headline, slot, rng))
    if truncated:
        out.append("...log truncated by tester (buffer full)")
        return "\n".join(out)
    if shown is not None:
        line("ERROR", _fill(rng.choice(shown.symptoms), slot, rng))
    if rng.random() < 0.35:
        line("WARN", rng.choice(_BENIGN_WARN))
    line("FAIL", f"TEST RESULT: FAIL code={fam.code}")
    return "\n".join(out)


def retest(rng: random.Random, cfg: WorldConfig, truth: Truth, action: str) -> str:
    """What the retest says after ``action``: 'real' (fixed), 'false' (passes, not fixed) or 'fail'."""
    if action == truth.fix:
        return "real"
    if truth.intermittent and rng.random() < cfg.p_intermittent_pass:
        return "false"
    if TEMPORARY_FIX.get(truth.fix) == action and rng.random() < cfg.p_temporary:
        return "false"
    return "fail"


def habit_order(rng: random.Random, truth: Truth) -> list[str]:
    """The actions a technician tries without CHIP: the family's usual order, sometimes shuffled."""
    order = list(truth.family_actions)
    if rng.random() < 0.3:
        rng.shuffle(order)
    return order


def taxonomy_ok() -> bool:
    """Every action the world can need is in the approved taxonomy."""
    fixes = {c.fix for f in FAMILY_BY_CODE.values() for c in f.causes} | {DRIFT_CAUSE[1].fix}
    return fixes <= set(ACTIONS) and NEW_FIRMWARE not in FIRMWARE
