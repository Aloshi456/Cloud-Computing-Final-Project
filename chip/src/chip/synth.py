"""Synthetic case generator.  EVERYTHING HERE IS FAKE.

Platforms, serials, logs, SOP text and outcomes are invented so the prototype can run
without proprietary data.  Results on this data show that the plumbing works; they say
nothing about how well the approach works on real failures.

The world model: each failure family has several hidden root causes, and each root
cause has exactly one fixing action.  Which cause is behind a failure depends on the
family, and for some causes on firmware or platform.  The log usually carries a symptom
line that points at the cause, but the line is sometimes missing and sometimes points at
the wrong cause, so the fix cannot be read off the failure code or the log alone.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .store import CaseStore

PLATFORMS = ["Atlas-G4", "Atlas-G5", "Borea-2U", "Cirrus-HD"]
FIRMWARE = ["4.3", "4.5", "4.6", "5.0"]
START = datetime(2026, 7, 1, 6, 0, 0)
SPAN_DAYS = 122

P_SYMPTOM_SHOWN = 0.85       # the log carries a symptom line at all
P_SYMPTOM_TRUE = 0.85        # ...and it points at the real cause
P_DIRECT = 0.55              # the technician goes straight to the right action
MAX_ATTEMPTS = 3             # then the case is escalated

# action_id: (name, sop chunk id or None, minutes, part consumed, when to apply, steps)
ACTIONS: dict[str, tuple] = {
    "A-017": ("Reseat DIMM {slot}", "SOP-MEM-04 §2", 10, None,
              "A single DIMM is not detected or its SPD cannot be read during memory initialisation.",
              "Power off, release the latches, remove and reinsert the DIMM until both latches click, retest."),
    "A-018": ("Replace DIMM {slot}", "SOP-MEM-04 §3", 20, "DIMM",
              "Memory training fails its margin tests, or correctable ECC errors stay on the same DIMM.",
              "Swap the DIMM for a known-good part of the same type, record the removed part, retest."),
    "A-019": ("Clean DIMM socket {slot} contacts", "SOP-MEM-04 §4", 15, None,
              "A DIMM is detected only intermittently, or the socket reports a contact resistance warning.",
              "Remove the DIMM, blow out and clean the socket contacts, inspect for bent pins, reinsert, retest."),
    "A-021": ("Reseat PSU {slot}", "SOP-PWR-02 §1", 8, None,
              "A power supply drops AC_OK briefly or loses PMBus communication.",
              "Pull the supply, check the bay connector, push it home until the latch engages, retest."),
    "A-022": ("Replace PSU {slot}", "SOP-PWR-02 §2", 15, "PSU",
              "A power supply shows output undervoltage or a latched internal fan fault.",
              "Swap the supply for a known-good unit, record the removed part, retest."),
    "A-023": ("Replace power cable {slot}", "SOP-PWR-02 §3", 8, "power cable",
              "Input voltage sags or AC input is lost on one supply while the redundant feed is healthy.",
              "Replace the AC cable for that supply, confirm the PDU outlet, retest."),
    "A-031": ("Reseat fan {slot}", "SOP-COOL-03 §1", 6, None,
              "One fan reads zero RPM or its presence pin is not asserted.",
              "Lift the fan module, check the connector, press it back until seated, retest."),
    "A-032": ("Replace fan {slot}", "SOP-COOL-03 §2", 10, "fan module",
              "A fan runs below its lower critical speed at full PWM or shows tach jitter.",
              "Swap the fan module for a known-good part, record the removed part, retest."),
    "A-033": ("Reseat fan board cable", "SOP-COOL-03 §3", 15, None,
              "Every fan in one zone reads zero RPM or the fan board does not answer on I2C.",
              "Open the chassis, reseat the fan board signal and power cables at both ends, retest."),
    "A-034": ("Reapply thermal paste and reseat heatsink", "SOP-COOL-03 §4", 30, "thermal paste",
              "A CPU asserts PROCHOT at low load or its temperature rises far above the thermal model.",
              "Remove the heatsink, clean both surfaces, apply fresh paste, torque in sequence, retest."),
    "A-035": ("Replace heatsink", "SOP-COOL-03 §5", 30, "heatsink",
              "A CPU trips thermally within seconds of power-on or the vapor chamber delta is abnormal.",
              "Fit a known-good heatsink with fresh paste, torque in sequence, retest."),
    "A-036": ("Refit airflow baffle", "SOP-COOL-03 §6", 10, None,
              "Several components overheat together while inlet temperature is normal, or airflow reads low.",
              "Check the baffle and blanking panels are present and seated, refit, retest."),
    "A-041": ("Reseat network cable and transceiver {slot}", "SOP-NET-05 §1", 5, None,
              "A network port has no carrier or its transceiver presence is flapping.",
              "Unplug the cable and transceiver, inspect, reinsert both until they latch, retest."),
    "A-042": ("Replace transceiver {slot}", "SOP-NET-05 §2", 8, "transceiver",
              "A transceiver reports low receive power or an EEPROM checksum error.",
              "Swap the transceiver for a known-good part, record the removed part, retest."),
    "A-043": ("Replace NIC {slot}", "SOP-NET-05 §3", 25, "NIC",
              "A network card is not enumerated on PCIe or reports an invalid MAC address.",
              "Replace the network card, record the removed part, retest."),
    "A-052": ("Validate / update BIOS firmware", "SOP-FW-01 §1", 40, None,
              "The failure is tied to a firmware revision: version mismatch, checksum warning or a missing table.",
              "Compare the BIOS version with the approved matrix, flash the approved image, AC cycle, retest."),
    "A-053": ("Reflash BMC firmware", "SOP-FW-01 §2", 35, None,
              "The BMC boot-loops, its image fails a CRC check, or its sensor tables are invalid.",
              "Flash the approved BMC image over the recovery path, cold reset the BMC, retest."),
    "A-054": ("Update NIC firmware", "SOP-FW-01 §3", 30, None,
              "A network card's NVM image is incompatible with the driver or link training hits a known firmware issue.",
              "Flash the approved NIC NVM image, AC cycle, retest."),
    "A-055": ("Update PSU firmware", "SOP-FW-01 §4", 30, None,
              "A power supply's firmware is below the minimum revision or rejects PMBus commands.",
              "Flash the approved PSU firmware through the BMC, AC cycle, retest."),
    "A-056": ("Update backplane firmware", "SOP-FW-01 §5", 30, None,
              "The drive backplane reports a wrong slot mapping or a CPLD revision mismatch.",
              "Flash the approved expander and CPLD images, AC cycle, retest."),
    "A-061": ("Reseat NVMe drive {slot}", "SOP-STO-06 §1", 5, None,
              "A drive is present but its PCIe link does not train, or it logs a surprise removal.",
              "Pull the drive carrier, inspect the connector, reinsert until the latch closes, retest."),
    "A-062": ("Replace NVMe drive {slot}", "SOP-STO-06 §2", 10, "NVMe drive",
              "A drive reports controller fatal status or a SMART critical warning.",
              "Swap the drive for a known-good part, record the removed part, retest."),
    "A-063": ("Replace backplane cable", "SOP-STO-06 §3", 25, "backplane cable",
              "A whole group of drive bays shows no presence or the backplane sideband signal is lost.",
              "Replace the cable between the controller and the backplane, retest."),
    "A-071": ("Reseat GPU {slot}", "SOP-GPU-07 §1", 12, None,
              "A GPU trains at reduced link width or its auxiliary power connector is not detected.",
              "Remove the GPU, check the aux power cable, reinsert and secure the bracket, retest."),
    "A-072": ("Reseat riser {slot}", "SOP-GPU-07 §2", 15, None,
              "A riser reports a presence mismatch or every device behind it is missing.",
              "Remove the riser assembly, inspect the edge connector, reinsert and secure, retest."),
    "A-073": ("Replace riser {slot}", "SOP-GPU-07 §3", 20, "riser",
              "The link stays degraded after a riser reseat or the riser port floods correctable errors.",
              "Swap the riser for a known-good part, record the removed part, retest."),
    "A-074": ("Replace GPU {slot}", "SOP-GPU-07 §4", 20, "GPU",
              "A GPU falls off the bus or reports uncorrectable memory errors.",
              "Swap the GPU for a known-good part, record the removed part, retest."),
    "A-081": ("AC power cycle and BMC cold reset", "SOP-SYS-08 §1", 10, None,
              "The BMC stops answering, or the system shows no POST activity with standby power present.",
              "Remove AC for 60 seconds, restore power, wait for the BMC to boot, retest."),
    "A-082": ("Clear CMOS", "SOP-SYS-08 §2", 12, None,
              "POST hangs on a corrupt NVRAM variable store or after a BIOS settings change.",
              "Power off, set the clear-CMOS jumper for 10 seconds, restore it, load defaults, retest."),
    # No approved SOP: these need engineering sign-off, so the confidence gate never fast-paths them.
    "A-091": ("Replace motherboard", None, 90, "motherboard",
              "Standby rails are absent or the board shows no management activity after an AC cycle.",
              "Engineering approval required."),
    "A-092": ("Replace BIOS flash chip", None, 60, "SPI flash",
              "The SPI flash cannot be identified or a BIOS reflash fails verification repeatedly.",
              "Engineering approval required."),
}


@dataclass
class Cause:
    fix: str
    weight: float
    symptoms: list[str]
    boost: dict[tuple[str, str], float] = field(default_factory=dict)


@dataclass
class Family:
    code: str
    kind: str
    headline: str
    stages: list[str]
    causes: list[Cause]


FAMILIES: list[Family] = [
    Family("DIMM_INIT_FAIL", "dimm", "DIMM {slot} initialisation failed", ["Board Test", "System Test"], [
        Cause("A-017", 5.0, ["SPD read timeout on DIMM {slot}",
                             "DIMM {slot} presence detect toggled during init"]),
        Cause("A-018", 3.0, ["Memory training failed: write leveling margin below threshold on {slot}",
                             "MRC: DIMM {slot} failed RxEye margin test"]),
        Cause("A-019", 1.2, ["DIMM {slot} detected intermittently across 3 POST retries",
                             "Contact resistance warning on socket {slot}"]),
        Cause("A-052", 0.6, ["MRC version mismatch: expected 0x4601 got 0x4500",
                             "Memory reference code revision not validated for this DIMM vendor"],
              {("firmware", "4.5"): 6.0}),
    ]),
    Family("DIMM_ECC_CORR", "dimm", "Correctable memory errors on DIMM {slot}", ["System Test", "Burn-In"], [
        Cause("A-018", 5.0, ["Correctable ECC count exceeded threshold on {slot}: 1{n}0 events/hr",
                             "Post-package repair attempted on {slot}, row repair failed"]),
        Cause("A-017", 2.0, ["ECC errors on {slot} cleared after warm reset, recurred within 10 min",
                             "ECC errors on {slot} appear on all data lanes at once"]),
        Cause("A-036", 1.0, ["DIMM {slot} temperature 8{n}C exceeds 85C limit",
                             "Inlet-to-DIMM temperature delta above spec"],
              {("platform", "Borea-2U"): 4.0}),
    ]),
    Family("PSU_FAULT", "psu", "Power supply {slot} fault", ["Board Test", "System Test", "Burn-In"], [
        Cause("A-021", 4.0, ["{slot} AC_OK deasserted then reasserted",
                             "PMBus communication lost to {slot} for 2 s"]),
        Cause("A-022", 4.0, ["{slot} output undervoltage: 11.{n}V on 12V rail",
                             "{slot} internal fan fault latched"]),
        Cause("A-023", 1.5, ["{slot} input voltage sag detected: 17{n}V",
                             "AC input lost on {slot}, redundant feed OK"]),
        Cause("A-055", 0.5, ["{slot} firmware revision 1.0{n} below minimum 1.12",
                             "{slot} PMBus status word reports unsupported command"],
              {("firmware", "4.3"): 6.0}),
    ]),
    Family("FAN_TACH_FAIL", "fan", "Fan {slot} tachometer failure", ["Board Test", "System Test", "Burn-In"], [
        Cause("A-031", 4.0, ["{slot} tach reads 0 RPM at PWM 60%",
                             "{slot} presence pin not asserted"]),
        Cause("A-032", 4.0, ["{slot} speed 1{n}00 RPM below lower critical at PWM 100%",
                             "{slot} tach jitter flags bearing wear"]),
        Cause("A-033", 1.5, ["All fans in zone 2 report 0 RPM",
                             "Fan board I2C mux not responding"]),
        Cause("A-053", 0.5, ["BMC fan table checksum invalid",
                             "Fan sensor polling stopped: BMC sensor task restarted"],
              {("firmware", "4.3"): 6.0}),
    ]),
    Family("NIC_LINK_DOWN", "nic", "Network port {slot} link down", ["System Test", "Final QA"], [
        Cause("A-041", 5.0, ["{slot} link down: no carrier",
                             "{slot} transceiver presence flapping"]),
        Cause("A-042", 3.0, ["{slot} transceiver RX power -1{n}.2 dBm below threshold",
                             "{slot} transceiver EEPROM checksum error"]),
        Cause("A-043", 1.2, ["{slot} PCIe device not enumerated",
                             "{slot} MAC address read as FF:FF:FF:FF:FF:FF"]),
        Cause("A-054", 0.6, ["{slot} NVM image version 2.{n} not compatible with driver",
                             "{slot} link training stuck in autonegotiation, known firmware issue"],
              {("firmware", "4.6"): 6.0}),
    ]),
    Family("BMC_NO_RESPONSE", "bmc", "BMC not responding", ["Board Test", "System Test", "Final QA"], [
        Cause("A-081", 5.0, ["IPMI over LAN timeout after 3 retries",
                             "BMC heartbeat LED solid, no blink"]),
        Cause("A-053", 3.0, ["BMC boot loop: watchdog reset count {n}",
                             "BMC firmware image CRC mismatch on primary partition"]),
        Cause("A-091", 0.8, ["BMC 3.3V standby rail absent",
                             "No BMC UART output after AC cycle"]),
    ]),
    Family("NVME_NOT_DETECTED", "nvme", "NVMe drive {slot} not detected", ["System Test", "Burn-In", "Final QA"], [
        Cause("A-061", 5.0, ["{slot} presence detected but PCIe link not trained",
                             "{slot} hot-plug event: surprise removal"]),
        Cause("A-062", 3.0, ["{slot} controller fatal status CFS=1",
                             "{slot} SMART critical warning 0x0{n}"]),
        Cause("A-063", 1.5, ["Bays 4 to 7 all report no presence",
                             "Backplane SGPIO signal lost"]),
        Cause("A-056", 0.6, ["Expander firmware 0.{n} reports wrong slot mapping",
                             "Backplane CPLD revision mismatch"],
              {("platform", "Cirrus-HD"): 5.0}),
    ]),
    Family("GPU_PCIE_TRAIN_FAIL", "gpu", "GPU {slot} PCIe link training failed", ["System Test", "Burn-In"], [
        Cause("A-071", 4.0, ["{slot} PCIe link trained at x8, expected x16",
                             "{slot} auxiliary power connector not detected"]),
        Cause("A-072", 2.5, ["Riser for {slot} reports presence mismatch",
                             "All devices behind the riser for {slot} are missing"]),
        Cause("A-073", 1.2, ["{slot} link degrades to Gen1 after riser reseat",
                             "Correctable AER errors flooding on riser upstream port"]),
        Cause("A-074", 1.5, ["{slot} GPU fell off the bus: Xid 79",
                             "{slot} GPU uncorrectable ECC errors in framebuffer"]),
        Cause("A-052", 0.5, ["PCIe equalization preset table missing for Gen5",
                             "BIOS PCIe bifurcation setting not applied"],
              {("firmware", "5.0"): 6.0}),
    ]),
    Family("CPU_THERMAL_TRIP", "cpu", "{slot} thermal trip", ["System Test", "Burn-In"], [
        Cause("A-034", 4.0, ["{slot} PROCHOT asserted at 4{n}% load",
                             "{slot} junction temperature 3{n}C above thermal model"]),
        Cause("A-035", 1.5, ["{slot} heatsink vapor chamber delta abnormal",
                             "{slot} thermal trip within 30 s of power on"]),
        Cause("A-036", 2.0, ["Airflow sensor reading 3{n}% below expected",
                             "Inlet temperature normal, CPU and VRM both over temperature"],
              {("platform", "Borea-2U"): 3.0}),
    ]),
    Family("POST_HANG", "sys", "System hung during POST", ["Board Test", "System Test", "Final QA"], [
        Cause("A-082", 4.0, ["POST code 0x19 hang: NVRAM variable store corrupt",
                             "Boot stuck after BIOS settings change"]),
        Cause("A-052", 3.0, ["BIOS checksum warning on boot block",
                             "POST code 0xD{n}: firmware volume not found"]),
        Cause("A-081", 2.0, ["POST code 00, no video, standby power present",
                             "Power sequencer stuck waiting for PGOOD"]),
        Cause("A-092", 0.7, ["SPI flash JEDEC ID read as 0x000000",
                             "BIOS reflash failed verification twice"]),
    ]),
]

_SLOTS = {
    "dimm": [f"{c}{i}" for c in "ABCD" for i in (1, 2)],
    "psu": ["PSU1", "PSU2"],
    "fan": [f"FAN{i}" for i in range(1, 7)],
    "nic": ["NIC1 port 1", "NIC1 port 2", "NIC2 port 1", "NIC2 port 2"],
    "nvme": [f"bay {i}" for i in range(8)],
    "gpu": [f"slot {i}" for i in range(1, 5)],
    "cpu": ["CPU0", "CPU1"],
    "bmc": [None], "sys": [None],
}

_INFO = ["Power sequencing complete, all rails in range", "BMC self test passed", "Inventory scan complete",
         "CPU0 microcode loaded", "Chassis inlet temperature 24C", "12V rail 12.08V", "PCIe enumeration started",
         "Fan zone 1 at 45% PWM", "NVRAM defaults verified", "Network boot disabled for test", "SEL cleared"]
_BENIGN_WARN = ["SEL log 80% full", "RTC drift 2 s corrected", "Chassis intrusion switch not configured",
                "Asset tag not programmed", "Front panel USB disabled by policy", "Serial console baud fallback to 115200"]


def taxonomy() -> tuple[list[dict], list[dict]]:
    """-> (action rows, SOP chunk rows) for the store."""
    actions, chunks = [], []
    for aid, (name, sop, _minutes, _part, when, steps) in ACTIONS.items():
        actions.append({"action_id": aid, "name": name, "sop": sop, "description": when})
        if sop:
            plain = " ".join(name.replace("{slot}", "").split())
            chunks.append({"id": sop, "page_id": sop.split(" ")[0], "version": "1",
                           "text": f"{plain}. When to apply: {when} Steps: {steps}"})
    return actions, chunks


def _fill(template: str, slot: str | None, rng: random.Random) -> str:
    return " ".join(template.replace("{slot}", slot or "").replace("{n}", str(rng.randint(1, 9))).split())


def _firmware(rng: random.Random, t: float) -> str:
    """Firmware mix drifts over the period: old revisions early, new ones late."""
    weights = [3.0 * (1 - t) + 0.3, 2.0, 1.5 + t, 3.0 * t + 0.2]
    return rng.choices(FIRMWARE, weights)[0]


def new_failure(rng: random.Random, when: datetime | None = None, t: float = 1.0) -> dict:
    """One fresh failure with its hidden truth under ``_truth`` (never stored)."""
    when = when or datetime.now()
    fam = rng.choice(FAMILIES)
    platform, firmware = rng.choice(PLATFORMS), _firmware(rng, t)
    ctx = {"platform": platform, "firmware": firmware}
    weights = []
    for c in fam.causes:
        w = c.weight
        for (key, value), mult in c.boost.items():
            if ctx[key] == value:
                w *= mult
        weights.append(w)
    cause = rng.choices(fam.causes, weights)[0]
    slot = rng.choice(_SLOTS[fam.kind])
    stage = rng.choice(fam.stages)
    serial = f"SN{rng.randint(10_000_000, 99_999_999)}"

    shown = None
    if rng.random() < P_SYMPTOM_SHOWN:
        others = [c for c in fam.causes if c is not cause]
        shown = cause if rng.random() < P_SYMPTOM_TRUE or not others else rng.choice(others)

    clock = when
    def stamp(level: str, msg: str) -> str:
        nonlocal clock
        clock += timedelta(seconds=rng.randint(1, 20))
        return f"[{clock:%Y-%m-%d %H:%M:%S}] {level:<5} {msg}"

    lines = [stamp("INFO", f"MTT run {rng.randint(10000, 99999)} start serial={serial} platform={platform} "
                           f"fw={firmware} stage={stage}")]
    lines += [stamp("INFO", m) for m in rng.sample(_INFO, rng.randint(2, 4))]
    if rng.random() < 0.5:
        lines.append(stamp("WARN", rng.choice(_BENIGN_WARN)))
    lines.append(stamp("ERROR", _fill(fam.headline, slot, rng)))
    if shown:
        lines.append(stamp("ERROR", _fill(rng.choice(shown.symptoms), slot, rng)))
    if rng.random() < 0.35:
        lines.append(stamp("WARN", rng.choice(_BENIGN_WARN)))
    lines.append(stamp("FAIL", f"TEST RESULT: FAIL code={fam.code}"))

    return {"serial": serial, "platform": platform, "firmware": firmware, "test_stage": stage,
            "failure_code": fam.code, "log_text": "\n".join(lines), "slot": slot,
            "opened_at": when.strftime("%Y-%m-%dT%H:%M:%S"),
            "_truth": {"fix": cause.fix, "family_actions": [c.fix for c in fam.causes]}}


def _technician_attempts(rng: random.Random, truth: dict) -> list[str]:
    """Actions a technician tries, in order.  Stops at the fix or after MAX_ATTEMPTS."""
    fix = truth["fix"]
    if rng.random() < P_DIRECT:
        return [fix]
    habit = list(truth["family_actions"])           # the family's usual order, most common first
    if rng.random() < 0.3:
        rng.shuffle(habit)
    return habit[:habit.index(fix) + 1][:MAX_ATTEMPTS]


def generate(store: CaseStore, n_cases: int = 600, seed: int = 7) -> dict:
    """Fill an empty store with the taxonomy, the SOP chunks and ``n_cases`` closed cases."""
    if store.counts()["cases"]:
        raise ValueError("the case store already has cases; delete it or use a new CHIP_DATA_DIR")
    rng = random.Random(seed)
    actions, chunks = taxonomy()
    store.put_actions(actions)
    store.put_sop_chunks(chunks)
    offsets = sorted(rng.uniform(0, SPAN_DAYS * 86400) for _ in range(n_cases))
    width = max(5, len(str(n_cases)))     # fixed width keeps string order == numeric order
    with store.bulk():
        _fill_cases(store, rng, offsets, width)
    return store.counts()


def _fill_cases(store: CaseStore, rng: random.Random, offsets: list[float], width: int) -> None:
    for i, off in enumerate(offsets):
        opened = START + timedelta(seconds=off)
        f = new_failure(rng, opened, t=off / (SPAN_DAYS * 86400))
        truth = f.pop("_truth")
        case_id = f"C-{i + 1:0{width}d}"
        store.open_case(case_id, **f)
        at = opened
        for action_id in _technician_attempts(rng, truth):
            minutes = max(2.0, round(rng.gauss(ACTIONS[action_id][2], ACTIONS[action_id][2] * 0.25), 1))
            at += timedelta(minutes=minutes + rng.uniform(2, 15))
            fixed = action_id == truth["fix"]
            store.record_action(case_id, action_id, "technician", "fixed" if fixed else "not_fixed",
                                time_min=minutes, parts=ACTIONS[action_id][3],
                                at=at.strftime("%Y-%m-%dT%H:%M:%S"))
            if fixed:
                break
        else:
            store.escalate(case_id, at=(at + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S"))
