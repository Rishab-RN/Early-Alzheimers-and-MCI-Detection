"""Unattended orchestrator for the 3-class plan (PLAN.md Steps 1-3). Replaces auto_pipeline.py's old binary queue.

  python src/run_mc_queue.py            # launch detached (Start-Process); safe to restart at any time

Loop every 2 min:
  1. ADNI preprocessing on the GPU until done (1 worker; never two GPU jobs at once).
  2. ADNI done -> cache 2 mm tensors + 1 mm hippocampal patches -> 3-class training queue on the GPU, one run at a time.
     OASIS-3 keeps preprocessing on the CPU (shard 1, plus shard 0 while the GPU is busy with training).
  3. Training queue done -> any unfinished OASIS-3 shard moves to the GPU.
  4. Post-training on ADNI only: 3-class baselines, final-model selection + freeze (select_final_mc.py).
  5. Everything preprocessed + frozen -> cache OASIS-3 -> frozen external evaluation and analyses (scripts that exist).
State: results/mc_pipeline_status.json; log: data/mc_queue.log. Each step leaves a marker in data/mc_markers/.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG = ROOT / "data" / "mc_queue.log"
MARK = ROOT / "data" / "mc_markers"
FLAGS = 0x00000008 | 0x00000200 if os.name == "nt" else 0
MAN = {"adni": ROOT / "data/manifests/adni.csv", "oasis3": ROOT / "data/manifests/oasis3.csv"}

# (model, head, dual, seed). "best" = backbone with the higher mean ADNI-val macro-AUROC over seeds 0-2.
QUEUE = [("resnet3d", "ordinal", False, s) for s in range(3)] + \
        [("medicalnet", "ordinal", False, s) for s in range(3)] + \
        [("best", "ordinal", True, s) for s in range(3)] + \
        [("resnet3d", "softmax", False, 0)]

# post steps: (marker, script args, needs_oasis)
POST = [("baselines_adni", ["baselines_mc.py"], False),
        ("freeze", ["select_final_mc.py"], False),
        ("cache_oasis", None, True),
        ("eval_external", ["evaluate_mc.py", "--external"], True),
        ("baselines_external", ["baselines_mc.py", "--external"], True),
        ("compare", ["compare_mc.py"], True),
        ("shift", ["shift_mc.py"], True),
        ("continuum", ["continuum.py"], True),
        ("fusion", ["fusion.py"], True),
        ("xai", ["xai_mc.py"], True),
        ("sensitivity", ["sensitivity_mc.py"], True),
        ("assets", ["make_assets_mc.py"], True)]


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def procs() -> list[str]:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
                         capture_output=True, text=True)
    return [l for l in out.stdout.splitlines() if l.strip()]


def running(pat: str, ps: list[str]) -> bool:
    return any(pat in c for c in ps)


def kill(pat: str) -> None:
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                    f"Where-Object {{ $_.CommandLine -like '*{pat}*' }} | "
                    "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"], capture_output=True)


# RAM guard (DECISIONS 2026-12-10: two MEMORY_MANAGEMENT 0x1A/0x3F bugchecks under heavy paging on the 16 GB laptop).
# A CPU preprocessing worker (the RAM-hungry extra job) starts only with >= START_GB available and is stopped
# below STOP_GB; it resumes later from the next scan. At most ONE extra CPU worker ever runs.
START_GB, STOP_GB = 8.5, 2.0
POST_MIN_GB = 2.0          # post-training steps start only with this much RAM free
RAMWAIT = [0.0]
CPU_THREADS = "6"                     # leave CPU headroom for the GPU job + the desktop


def avail_gb() -> float:
    import ctypes
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30



def power_status() -> tuple[bool, int]:
    """(on_charger, battery_percent) via GetSystemPowerStatus."""
    import ctypes
    class SPS(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
                    ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    st = SPS()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st))
    return st.ACLineStatus == 1, int(st.BatteryLifePercent)


POWER = {"on_ac": True, "since": time.time()}


def power_watch() -> None:
    """Every 2 s: if the charger drops, stop GPU/CPU jobs at once (training resumes from its last epoch later)."""
    while True:
        try:
            ac, pct = power_status()
            if not ac and POWER["on_ac"]:
                POWER.update(on_ac=False, since=time.time())
                POWER["lost_count"] = POWER.get("lost_count", 0) + 1
                for pat in ("*train_mc.py*", "*preprocess.py*", *(f"*src/{a[0]}*" for _, a, _ in POST if a),
                            "*cache_tensors.py*", "*cache_patches.py*"):
                    kill(pat)                     # every pipeline GPU/CPU job: the worn battery trips "critical" in ~25 s under load
                log(f"POWER: charger lost (battery {pct}%) -> stopped all pipeline jobs; will resume on charger")
            elif ac and not POWER["on_ac"]:
                POWER.update(on_ac=True, since=time.time())
                log(f"POWER: charger back (battery {pct}%); resuming in 2 min")
        except Exception as e:
            log(f"power watch error: {e}")
        time.sleep(2)


def power_ok() -> bool:
    return POWER["on_ac"] and time.time() - POWER["since"] > 120

def spawn(args: list[str], logname: str) -> None:
    lf = (ROOT / "data" / logname).open("ab")
    env = dict(os.environ, nnUNet_n_proc_DA="1", PYTHONUNBUFFERED="1", FOR_DISABLE_CONSOLE_CTRL_HANDLER="1")
    if "--device" in args and "cpu" in args:
        env.update(OMP_NUM_THREADS=CPU_THREADS, MKL_NUM_THREADS=CPU_THREADS, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=CPU_THREADS)
    subprocess.Popen([PY, *args], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, creationflags=FLAGS, env=env)


def manage_oasis(ps: list[str], o_left: list[int], gpu_allowed: bool) -> None:
    """OASIS-3 preprocessing: one CPU worker under the RAM guard; shard 0 also on the GPU once the GPU is free."""
    mem = avail_gb()
    cpu = [c for c in ps if "oasis3.csv" in c and "--device cpu" in c]
    gpu = [c for c in ps if "oasis3.csv" in c and "--device cpu" not in c]
    if cpu and mem < STOP_GB:
        kill("*oasis3.csv*--device cpu*"); log(f"RAM guard: {mem:.1f} GB available -> paused OASIS-3 CPU worker")
        return
    gsh = None
    if gpu_allowed and not gpu:
        cpu_sh = {sh for sh in (0, 1) if any(f"--shard {sh}" in c for c in cpu)}
        gsh = next((sh for sh in (0, 1) if o_left[sh] > 0 and sh not in cpu_sh), None)   # any shard with work left
        if gsh is not None:
            spawn(["src/preprocess.py", "--manifest", str(MAN["oasis3"]), "--shard", str(gsh), "--nshards", "2"], f"pp_oasis_gpu{gsh}.out")
            log(f"launched OASIS-3 shard {gsh} on GPU ({o_left[gsh]} left)")
            gpu = [f"--shard {gsh}"]
    if not cpu and mem >= START_GB:
        busy = {sh for sh in (0, 1) if any(f"--shard {sh}" in c for c in gpu)}
        for sh in (1, 0):
            if o_left[sh] > 0 and sh not in busy:
                spawn(["src/preprocess.py", "--manifest", str(MAN["oasis3"]), "--shard", str(sh), "--nshards", "2",
                       "--device", "cpu"], f"pp_oasis_cpu{sh}.out")
                log(f"launched OASIS-3 shard {sh} on CPU ({o_left[sh]} left, {mem:.1f} GB RAM available)")
                break


def outstanding(cohort: str, shard: int | None = None, nshards: int = 2) -> int:
    done = set()
    for q in glob.glob(str(ROOT / "data/preprocessed" / cohort / "qc_*.csv")):
        with open(q, newline="", encoding="utf-8") as fh:
            done |= {r["key"] for r in csv.DictReader(fh)}
    with MAN[cohort].open(newline="", encoding="utf-8") as fh:
        keys = [r["key"] for r in csv.DictReader(fh)]
    if shard is not None:
        keys = [k for i, k in enumerate(keys) if i % nshards == shard]
    return sum(k not in done for k in keys)


def marker(name: str) -> Path:
    return MARK / f"{name}.done"


def run_sync(args: list[str], name: str) -> bool | None:
    log(f"step {name}: {' '.join(args)}")
    lost0 = POWER.get("lost_count", 0)
    with (ROOT / "data" / f"mc_{name}.log").open("ab") as lf:
        r = subprocess.run([PY, *args], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONUNBUFFERED="1", FOR_DISABLE_CONSOLE_CTRL_HANDLER="1"))
    if r.returncode != 0 and POWER.get("lost_count", 0) != lost0:
        log(f"step {name}: interrupted by charger loss; will re-run from the start on charger (not counted as a failure)")
        return None
    if r.returncode == 0:
        marker(name).write_text(time.strftime("%Y-%m-%dT%H:%M"))
        log(f"step {name}: done")
        return True
    log(f"step {name}: FAILED (exit {r.returncode}); see data/mc_{name}.log")
    return False


def run_id(model, head, dual, seed) -> str:
    return f"{model}{'_dual' if dual else ''}_cn_mci_ad{'' if head == 'ordinal' else '_' + head}_s{seed}"


def done_runs() -> set:
    return {Path(p).name[:-9] for p in glob.glob(str(ROOT / "results/predictions/*_adni.csv"))}


def best_backbone() -> str | None:
    idx = ROOT / "results/runs_index.csv"
    if not idx.exists():
        return None
    d = pd.read_csv(idx)
    sc = {}
    for m in ("resnet3d", "medicalnet"):
        ids = [run_id(m, "ordinal", False, s) for s in range(3)]
        r = d[d.run_id.isin(ids)].drop_duplicates("run_id", keep="last")
        if len(r) < 3:
            return None
        sc[m] = r.status.str.extract(r"mauc=([0-9.]+)")[0].astype(float).mean()
    return max(sc, key=sc.get)


def next_run(done: set, skip: set = frozenset()):
    for m, h, d, s in QUEUE:
        if m == "best":
            m = best_backbone()
            if m is None:
                return None
        if run_id(m, h, d, s) not in done and run_id(m, h, d, s) not in skip:
            return m, h, d, s
    return "ALL_DONE"


def main() -> None:
    MARK.mkdir(parents=True, exist_ok=True)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    log("run_mc_queue started (idle sleep blocked while running)")
    import threading
    POWER["on_ac"] = power_status()[0]; POWER["since"] = 0 if POWER["on_ac"] else time.time()
    threading.Thread(target=power_watch, daemon=True).start()
    failures: dict[str, int] = {}
    batt_log: list[tuple[float, int]] = []
    while True:
        ac, pct = power_status()
        batt_log = [(t, b) for t, b in batt_log if time.time() - t < 1800] + [(time.time(), pct)]
        if ac and len(batt_log) > 20 and batt_log[0][1] - pct >= 5:
            log(f"POWER warning: battery fell {batt_log[0][1]}% -> {pct}% in 30 min while on charger (charger not keeping up)")
            batt_log = batt_log[-1:]
        if not power_ok():
            time.sleep(10); continue
        ps = procs()
        if running("preprocess.py", ps) and avail_gb() < 0.7:          # emergency: only if sustained for ~30 s
            low = [avail_gb() for _ in range(3) if not time.sleep(10)]
            if max(low) < 0.7:
                kill("*preprocess.py*"); log(f"RAM guard: {max(low):.1f} GB available for 30 s -> paused ALL preprocessing for 5 min")
                time.sleep(300); continue
        a_left = outstanding("adni")
        o_left = [outstanding("oasis3", 0), outstanding("oasis3", 1)]
        training = running("train_mc.py", ps)
        status = {"time": time.strftime("%Y-%m-%dT%H:%M"), "ram_available_gb": round(avail_gb(), 1), "adni_outstanding": a_left, "oasis3_outstanding": sum(o_left),
                  "done_runs": sorted(r for r in done_runs() if "cn_mci_ad" in r), "markers": sorted(p.stem for p in MARK.glob("*.done"))}

        # ---- 1. ADNI preprocessing on GPU
        if a_left > 0:
            if not running("adni.csv", ps) and avail_gb() >= STOP_GB:
                spawn(["src/preprocess.py", "--manifest", str(MAN["adni"])], "pp_adni_gpu.out")
                log(f"launched ADNI GPU preprocessing ({a_left} left)")
            manage_oasis(ps, o_left, gpu_allowed=False)
        else:
            # ---- 2. cache ADNI, then training
            if not marker("cache_adni").exists() and not running("adni.csv", ps):
                ok = run_sync(["src/cache_tensors.py", "--cohort", "adni", "--res", "2.0"], "cache_adni_t") and \
                     run_sync(["src/cache_patches.py", "--cohort", "adni"], "cache_adni_p")
                if ok:
                    marker("cache_adni").write_text("ok")
                continue
            nxt = next_run(done_runs(), {r for r, n in failures.items() if n >= 99})
            queue_done = nxt == "ALL_DONE"
            gpu_pp = any("preprocess.py" in c and "--device cpu" not in c and "Get-CimInstance" not in c for c in ps)
            if not training and nxt not in (None, "ALL_DONE") and not gpu_pp:
                m, h, d, s = nxt
                rid = run_id(m, h, d, s)
                if failures.get(rid, 0) >= 2:
                    log(f"{rid} failed twice; skipping"); failures[rid] = 99
                else:
                    args = ["src/train_mc.py", "--model", m, "--head", h, "--seed", str(s), "--res", "2.0"] + (["--dual"] if d else [])
                    spawn(args, "train_mc_queue.log")
                    failures[rid] = failures.get(rid, 0) + 1
                    log(f"launched {rid}")
                    time.sleep(60)
                    continue

            # ---- OASIS-3 preprocessing (RAM-guarded CPU worker; GPU once the training queue is done)
            manage_oasis(ps, o_left, gpu_allowed=queue_done and not training)

            # ---- 4/5. post-training steps
            if queue_done and not training:
                for name, args, needs_oasis in POST:
                    if marker(name).exists() or failures.get(name, 0) >= 2:
                        continue
                    if needs_oasis and (sum(o_left) > 0 or running("oasis3.csv", ps)):
                        break
                    if avail_gb() < POST_MIN_GB:                 # don't start a heavy step into a RAM crunch
                        if time.time() - RAMWAIT[0] > 600:
                            log(f"step {name}: waiting for RAM ({avail_gb():.1f} GB available, need {POST_MIN_GB})"); RAMWAIT[0] = time.time()
                        break
                    if args is None:
                        ok = run_sync(["src/cache_tensors.py", "--cohort", "oasis3", "--res", "2.0"], "cache_oasis_t") and \
                             run_sync(["src/cache_patches.py", "--cohort", "oasis3"], "cache_oasis_p")
                        if ok:
                            marker(name).write_text("ok")
                    elif not power_ok():
                        break
                    elif not (ROOT / "src" / args[0]).exists():
                        log(f"step {name}: {args[0]} not written yet; waiting")
                        break
                    elif run_sync(["src/" + args[0], *args[1:]], name) is False:
                        failures[name] = failures.get(name, 0) + 1
                    break                       # one step per loop iteration
                else:
                    if all(marker(n).exists() for n, _, _ in POST):
                        log("ALL STEPS DONE"); status["finished"] = True
                        (ROOT / "results/mc_pipeline_status.json").write_text(json.dumps(status, indent=1))
                        return
        (ROOT / "results/mc_pipeline_status.json").write_text(json.dumps(status, indent=1))
        time.sleep(60)


if __name__ == "__main__":
    main()
