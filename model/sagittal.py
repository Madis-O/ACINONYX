#sagittal.py  BP2's 2D running model, equations of motion in CasADi
# Torso (x, y, pitch) + fore and hind leg (hip, knee, shank slide spring), Fig S1 of arXiv:2609.13290. gives M(q), C(q,qd), G(q), spring force, feet + jacobians. python model/sagittal.py runs the energy check.
import tomllib
from pathlib import Path
import casadi as ca
import numpy as np

CFG = Path(__file__).resolve().parents[1] / "acinonyx.toml"
G0 = 9.81
NAMES = ["x", "y", "th", "hip_F", "knee_F", "sl_F", "hip_H", "knee_H", "sl_H"]
ACT = [3, 4, 6, 7]   # hip_F knee_F hip_H knee_H get motors
SPR = [5, 8]         # shank slides, spring only


def u(a):
    # unit vector along a link. a = 0 hangs straight down, + swings the foot forward
    return ca.vertcat(ca.sin(a), -ca.cos(a))


ROBOTS = ("bp2", "acx")


def load_cfg(robot="bp2"):
    """bp2 = the calibration copy as is. acx = same calibrated 2D body, our leg + RS04 + real back-EMF trapezoid at our bus"""
    if not CFG.exists():
        raise SystemExit(f"no config at {CFG}")
    c = tomllib.loads(CFG.read_text())
    p = dict(c["bp2_sag"])
    if robot == "bp2":
        return p
    if robot != "acx":
        raise SystemExit(f"robot must be one of {ROBOTS}, got {robot!r}")
    leg, a, bus = c["leg"], c["actuator"], c["bus"]
    # [M] torso + link inertias stay BP2's: our [body] numbers are BP2 placeholders and the 2D mass split only exists for BP2
    p.update(L1=leg["thigh_m"], L2=leg["shank_m"], L3=leg["toe_m"], Ls0=leg["spring_rest_m"],
             m1=leg["thigh_mass_kg"], m2=leg["shank_mass_kg"], m3=leg["toe_mass_kg"],
             kp=leg["spring_k_nm"], kd=leg["spring_c_nsm"], mu=c["contact"]["mu"],
             r1=a["ratio"], r2=a["ratio"], tau_max=a["tau_peak"],
             w_max=a["w_noload_48"] * bus["v_oc"] / a["v_nominal"],   # no-load scales with bus V [M]
             torque_curve="trapezoid")
    if a["rotor_inertia_kgm2"] > 0:
        p["Im"] = a["rotor_inertia_kgm2"]
    else:
        print(f"[acx] RS04 rotor inertia not in the config yet, using the BP2 guess Im = {p['Im']} [M]")
    return p


def build(p=None, robot="bp2"):
    p = p or load_cfg(robot)
    q, qd = ca.SX.sym("q", 9), ca.SX.sym("qd", 9)
    x, y, th = q[0], q[1], q[2]
    e = ca.vertcat(ca.cos(th), ca.sin(th))   # body axis, forward
    base = ca.vertcat(x, y)

    # (mass, inertia, com position, absolute angle) per body
    bodies = [(p["m0"], p["I0"], base + p["l0"] * e, th)]
    feet, arm = [], []
    for s, (ih, ik, isl) in ((1, (3, 4, 5)), (-1, (6, 7, 8))):
        hip = base + s * p["L0"] * e
        a1 = th + q[ih]
        knee = hip + p["L1"] * u(a1)
        a2 = a1 + q[ik]
        toe0 = knee + (p["L2"] + p["Ls0"] - q[isl]) * u(a2)   # slide = spring compression, toe moves up the shank
        bodies += [(p["m1"], p["I1"], hip + p["l1"] * u(a1), a1),
                   (p["m2"], p["I2"], knee + p["l2"] * u(a2), a2),
                   (p["m3"], p["I3"], toe0 + p["l3"] * u(a2), a2)]
        feet.append(toe0 + p["L3"] * u(a2))
        arm += [(ih, p["r1"]), (ik, p["r2"])]

    T, V = 0, 0
    for m, I, c, a in bodies:
        v = ca.jtimes(c, q, qd)
        w = ca.jtimes(a, q, qd)
        T += 0.5 * m * ca.dot(v, v) + 0.5 * I * w**2
        V += m * G0 * c[1]
    for i, r in arm:   # [M] reflected rotor inertia on the joint only, rotor mass ignored
        T += 0.5 * r**2 * p["Im"] * qd[i] ** 2

    dTdqd = ca.gradient(T, qd)
    M = ca.jacobian(dTdqd, qd)
    C = ca.jacobian(dTdqd, q) @ qd - ca.gradient(T, q)
    G = ca.gradient(V, q)
    tp = ca.SX.zeros(9)
    for i in SPR:
        tp[i] = -p["kp"] * q[i] - p["kd"] * qd[i]
    ft = ca.vertcat(*feet)          # [xF, yF, xH, yH]
    J = ca.jacobian(ft, q)
    E = T + V + sum(0.5 * p["kp"] * q[i] ** 2 for i in SPR)

    B = np.zeros((9, 4))
    B[ACT, range(4)] = 1.0
    f = lambda n, ins, outs: ca.Function(n, ins, outs)
    return {"M": f("M", [q], [M]), "C": f("C", [q, qd], [C]), "G": f("G", [q], [G]),
            "tp": f("tp", [q, qd], [tp]), "feet": f("feet", [q], [ft]), "J": f("J", [q], [J]),
            "E": f("E", [q, qd], [E]), "B": B, "p": p,
            "mass": sum(b[0] for b in bodies)}


def energy_check():
    """no motors, no ground, no damping -> energy has to stay put. if it drifts the EOM are wrong"""
    p = dict(load_cfg(), kd=0.0)
    mdl = build(p)
    q, qd = ca.SX.sym("q", 9), ca.SX.sym("qd", 9)
    qdd = ca.solve(mdl["M"](q), -mdl["C"](q, qd) - mdl["G"](q) + mdl["tp"](q, qd))
    f = ca.Function("f", [q, qd], [qdd])

    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 0.5, 9); x[5] = x[8] = 0.01
    v = rng.uniform(-3, 3, 9)
    E0 = float(mdl["E"](x, v))
    dt, n = 1e-4, 10000
    for _ in range(n):   # RK4, 1 s
        k1x, k1v = v, np.array(f(x, v)).ravel()
        k2x, k2v = v + dt / 2 * k1v, np.array(f(x + dt / 2 * k1x, v + dt / 2 * k1v)).ravel()
        k3x, k3v = v + dt / 2 * k2v, np.array(f(x + dt / 2 * k2x, v + dt / 2 * k2v)).ravel()
        k4x, k4v = v + dt * k3v, np.array(f(x + dt * k3x, v + dt * k3v)).ravel()
        x = x + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    E1 = float(mdl["E"](x, v))
    Mq = np.array(mdl["M"](x))
    print(f"model mass {mdl['mass']:.2f} kg (torso + 2 legs)")
    print(f"M symmetric {np.allclose(Mq, Mq.T)}, min eig {np.linalg.eigvalsh(Mq).min():.2e}")
    print(f"energy {E0:.4f} -> {E1:.4f} J over 1 s, drift {abs(E1 - E0) / abs(E0):.2e}")
    if abs(E1 - E0) / abs(E0) > 1e-6:
        raise SystemExit("energy drifts, EOM are wrong")


if __name__ == "__main__":
    energy_check()
