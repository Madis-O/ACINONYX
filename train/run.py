#run.py  Capped Acinonyx training run
# Copy of Mac's run.py: rsl_rl training with kill switches for wall clock, NaN / blown-up sims, GPU above 87 C for 2 min. checkpoints land in train/logs.
# usage (from ACINONYX/train): uv run --project ../../IsaacLab --extra importers python run.py [max_iterations] [num_envs] [cap_hours] [stop_at HH:MM] [resume .pt]
import os
import sys
import time
import datetime
import threading
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ITERS = sys.argv[1] if len(sys.argv) > 1 else "3000"
ENVS = sys.argv[2] if len(sys.argv) > 2 else "4096"
CAP_H = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
STOP_AT = sys.argv[4] if len(sys.argv) > 4 else "09:50"
RESUME = sys.argv[5] if len(sys.argv) > 5 else None
TEMP_MAX, TEMP_SECS = 87, 120
REW_MAX = 50.0                       # per-step reward beyond this = broken sim, see _checked_step
NAN_EVERY = 50                       # env steps between NaN checks, every step would stall the GPU
TEMP_LOG = os.path.join(HERE, "logs", "gpu_temp.log")


def die(why):
    print(f"\n!!!!! STOPPING: {why} !!!!!\n", flush=True)
    os._exit(2)                      # hard stop, last checkpoint on disk is what you get


def clock():
    now = datetime.datetime.now()
    hh, mm = map(int, STOP_AT.split(":"))
    stop = now.replace(hour=hh, minute=mm, second=0)
    if stop < now:
        stop += datetime.timedelta(days=1)
    left = min(CAP_H * 3600, (stop - now).total_seconds())
    print(f"[run] wall clock cap {left/3600:.2f} h (cap {CAP_H} h or {STOP_AT}, whichever first)", flush=True)
    time.sleep(left)
    die(f"time cap hit after {left/3600:.2f} h")


def gpu_watch():
    hot_since = None
    os.makedirs(os.path.dirname(TEMP_LOG), exist_ok=True)
    last_log = 0
    while True:
        try:
            t = float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0])
        except Exception as e:      # can't read the temp = can't guarantee the 87 C rule, so stop
            die(f"nvidia-smi failed: {e}")
        now = time.time()
        if now - last_log > 60:
            with open(TEMP_LOG, "a") as f:
                f.write(f"{datetime.datetime.now():%H:%M:%S} {t}\n")
            last_log = now
        hot_since = (hot_since or now) if t > TEMP_MAX else None
        if hot_since and now - hot_since >= TEMP_SECS:
            die(f"GPU at {t} C, above {TEMP_MAX} C for {TEMP_SECS} s")
        time.sleep(10)


import torch  # noqa: E402
import acx_task  # noqa: E402,F401  registers Acx-Sprint
import acx_getup  # noqa: E402,F401  registers Acx-GetUp
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402

_step = ManagerBasedRLEnv.step
_n = [0]
_bad = [0, 0]   # blown-up env-steps, total env-steps
def _checked_step(self, action):  # noqa: E302
    out = _step(self, action)
    _n[0] += 1
    rew = out[1]
    # junk = NaN/inf, or huge-but-finite from a sim going haywire. normal steps are ~0.05, a fall is -4.
    # sprint run 1 died from one 1e17 step: value loss exploded, then the policy went NaN (std < 0 crash)
    bad = ~torch.isfinite(rew) | (rew.abs() > REW_MAX)
    if bad.any():
        # blew_up() resets that env, only its reward for this one step is junk. zero it, count it
        _bad[0] += int(bad.sum())
        rew.masked_fill_(bad, 0.0)
        print(f"[run] {int(bad.sum())} env(s) blew up at env step {_n[0]}, total {_bad[0]}", flush=True)
    _bad[1] += rew.numel()
    if _bad[0] > 100 and _bad[0] > 1e-4 * _bad[1]:
        die(f"sims blowing up too often: {_bad[0]} of {_bad[1]} env-steps")
    if _n[0] % NAN_EVERY == 0 and not (torch.isfinite(out[1]).all() and torch.isfinite(out[0]["policy"]).all()):
        die(f"NaN in obs/reward at env step {_n[0]}")
    return out
ManagerBasedRLEnv.step = _checked_step  # noqa: E305

# keep Windows out of Modern Standby while we train. going to standby mid-CUDA killed the driver twice (13 Dec).
# just a per-process request like a video player makes, gone when this exits. no power settings touched
if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)   # CONTINUOUS | SYSTEM | DISPLAY
    if os.environ.get("ACX_BLACK"):   # black screen for the OLED, dies with this process (blackout.pyw watches our pid)
        import subprocess
        pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        subprocess.Popen([pyw, os.path.join(os.path.dirname(os.path.abspath(__file__)), "blackout.pyw"), str(os.getpid())])
threading.Thread(target=clock, daemon=True).start()
threading.Thread(target=gpu_watch, daemon=True).start()
TASK = os.environ.get("ACX_TASK", "Acx-Sprint")
args = ["--rl_library", "rsl_rl", "--task", TASK, "--max_iterations", ITERS, "--num_envs", ENVS, "--seed", "1"]
if RESUME:
    args += ["--checkpoint", os.path.abspath(RESUME)]
sys.argv = [sys.argv[0]] + args   # hydra peeks at argv, make it look like the normal cli
sys.exit(run_train_cli(args))
