#guard.py  Overnight babysitter for the laptop
# Pauses my heavy jobs (colloc, heph) above 80 C and lets them go again under 72 C, checks the OLED blackout every 30 min, kills only those jobs at the stop time.
# usage: .venv/Scripts/python tools/guard.py [stop HH:MM]   logs to out/guard.log
import datetime
import subprocess
import sys
import time
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "out" / "guard.log"
BLACKOUT = ROOT / "train" / "blackout.pyw"
PYW = ROOT / ".venv" / "Scripts" / "pythonw.exe"
HOT, COOL = 80.0, 72.0          # C. pause above HOT, resume below COOL. 80 with the external cooler on, was 75 for quiet nights
JOBS = ("colloc.py", "heph", "hephaestus")   # my heavy stuff, nothing else gets touched
STOP = sys.argv[1] if len(sys.argv) > 1 else "10:58"


def log(msg):
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a") as f:
        f.write(f"{datetime.datetime.now():%H:%M:%S} {msg}\n")


def temp_c():
    """ACPI thermal zone, no admin needed. kelvin*10 -> C. None if Windows won't say"""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation).HighPrecisionTemperature"],
                         capture_output=True, text=True, timeout=30).stdout.split()
    vals = [int(x) / 10 - 273.15 for x in out if x.strip().isdigit()]
    return max(vals) if vals else None


def jobs():
    me = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if "Project cunt" in cmd and any(j in cmd for j in JOBS) and "guard.py" not in cmd:
            me.append(p)
            try:   # venv python is a launcher, the real interpreter is its child and doesn't say Project cunt
                me += p.children(recursive=True)
            except psutil.Error:
                pass
    return list({p.pid: p for p in me}.values())


def blackout_up():
    return any("blackout.pyw" in " ".join(p.info["cmdline"] or []) for p in psutil.process_iter(["cmdline"]))


def main():
    hh, mm = map(int, STOP.split(":"))
    now = datetime.datetime.now()
    stop = now.replace(hour=hh, minute=mm, second=0)
    if stop < now:
        stop += datetime.timedelta(days=1)
    log(f"guard up, stop at {stop:%H:%M}, pause > {HOT} C, resume < {COOL} C")
    paused, last_black = False, 0.0
    while datetime.datetime.now() < stop:
        t = temp_c()
        if t is None:
            log("can't read temperature, pausing jobs to be safe")
        if (t is None or t > HOT) and not paused:
            for p in jobs():
                try:
                    p.suspend()
                except psutil.Error:
                    pass
            paused = True
            log(f"PAUSE at {t} C")
        elif paused and t is not None and t < COOL:
            for p in jobs():
                try:
                    p.resume()
                except psutil.Error:
                    pass
            paused = False
            log(f"resume at {t:.1f} C")
        if time.time() - last_black > 1800:
            if blackout_up():
                log(f"blackout ok, {t:.1f} C, {len(jobs())} jobs")
            else:
                subprocess.Popen([str(PYW), str(BLACKOUT)])
                log("blackout was GONE, restarted in hold mode")
            last_black = time.time()
        time.sleep(30)
    for p in jobs():
        try:
            p.resume()
            p.kill()
        except psutil.Error:
            pass
    log("stop time, killed my jobs. done")


if __name__ == "__main__":
    main()
