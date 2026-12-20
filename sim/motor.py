#motor.py  Acinonyx joint motor: back-EMF trapezoid, armature, battery sag, regen clamp
# Same clip as Mac's mac.drive / MacMotor, but w0 moves with the bus voltage and the pack sags under load. numbers from acinonyx.toml. tests: python -m unittest sim/test_motor.py
import math
import tomllib
from pathlib import Path
import numpy as np

CFG = Path(__file__).resolve().parents[1] / "acinonyx.toml"


def load_cfg():
    if not CFG.exists():
        raise SystemExit(f"no config at {CFG}")
    c = tomllib.loads(CFG.read_text())
    return derive(c["actuator"]), c["bus"]


def derive(a, ratio=None):
    """frameless motor + gearbox -> joint side numbers. ratio overrides the toml (for the sweep)"""
    a = dict(a)
    if ratio is not None:
        a["ratio"] = float(ratio)
    a["tau_peak"] = a["motor_tau_peak"] * a["ratio"] * a["gear_eff"]
    a["w_noload"] = a["motor_w0_rpm"] * 2 * math.pi / 60 / a["ratio"]   # rad/s at the joint, at motor_v
    a["v_nominal"] = a["motor_v"]
    return a



def knee(a):
    """knee rides a belt after the gearbox: more torque, less speed, more reflected rotor"""
    k, kb = dict(a), a.get("knee_belt", 1.0)
    k["ratio"] = a["ratio"] * kb
    k["tau_peak"] = a["tau_peak"] * kb * a.get("knee_belt_eff", 1.0)
    k["w_noload"] = a["w_noload"] / kb
    return k

def w0(a, v_bus):
    # no-load speed scales with bus voltage [M]
    if not a["v_min"] <= v_bus <= a["v_max"] * 1.05:
        raise SystemExit(f"bus {v_bus:.1f} V outside {a['name']} range {a['v_min']}-{a['v_max']} V")
    return a["w_noload"] * v_bus / a["v_nominal"]


def clip(tau_cmd, w, a, v_bus):
    """full torque at standstill, pushing torque gone at w0, past w0 it HAS to brake. same as Mac's clip"""
    cap, r = a["tau_peak"], w / w0(a, v_bus)
    hi = np.clip(cap * (1 - r), -cap, cap)
    lo = np.clip(cap * (-1 - r), -cap, cap)
    return np.clip(tau_cmd, lo, hi)


def armature(a):
    """reflected rotor inertia at the joint, ratio^2 * rotor. fail loud while the datasheet number is missing"""
    if a["rotor_inertia_kgm2"] <= 0:
        raise SystemExit(f"{a['name']} rotor_inertia_kgm2 not set in acinonyx.toml, get it from the datasheet/STEP")
    return a["ratio"] ** 2 * a["rotor_inertia_kgm2"]


def bus(p_mech, b):
    """pack voltage + current for a mech power draw. v = v_oc - I R, I = P / v. no copper/driver losses yet [M]
    regen (P < 0) gets clamped at regen_max_a. returns v, i, regen power actually taken"""
    if p_mech < 0:
        i = max(p_mech / b["v_oc"], -b["regen_max_a"])
        v = b["v_oc"] - i * b["r_pack_ohm"]
        return v, i, i * v
    disc = b["v_oc"] ** 2 - 4 * b["r_pack_ohm"] * p_mech
    if disc < 0:
        raise SystemExit(f"pack can't deliver {p_mech:.0f} W through {b['r_pack_ohm']} ohm, it collapses")
    v = (b["v_oc"] + disc ** 0.5) / 2
    return v, p_mech / v, p_mech


def step(tau_cmd, w, a, b, v_bus):
    """one control step: clip at the current bus voltage, then sag the bus and clamp regen.
    braking torques get scaled down if the pack can't take the regen current. returns tau, new v_bus, pack current"""
    tau = clip(np.asarray(tau_cmd, float), np.asarray(w, float), a, v_bus)
    p = float(np.sum(tau * w))
    v, i, p_taken = bus(p, b)
    if p < p_taken:   # regen clamped: shave the braking joints until the power fits
        brake = tau * w < 0
        p_drive = float(np.sum((tau * w)[~brake]))
        p_brake = float(np.sum((tau * w)[brake]))
        tau = np.where(brake, tau * (p_taken - p_drive) / p_brake, tau)
    return tau, v, i
