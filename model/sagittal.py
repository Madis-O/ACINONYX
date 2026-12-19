#sagittal.py  BP2's 2D running model, equations of motion in CasADi
# Torso (x, y, pitch) + fore and hind leg (hip, knee, shank slide spring), Fig S1 of arXiv:2609.13290. gives M(q), C(q,qd), G(q), spring force, feet + jacobians. python model/sagittal.py runs the energy check.
import sys
import tomllib
from pathlib import Path
import casadi as ca
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import motor  # noqa: E402  frameless motor + ratio -> joint torque / speed

CFG = Path(__file__).resolve().parents[1] / "acinonyx.toml"
G0 = 9.81
NAMES = ["x", "y", "th", "hip_F", "knee_F", "sl_F", "hip_H", "knee_H", "sl_H"]
ACT = [3, 4, 6, 7]   # hip_F knee_F hip_H knee_H get motors
SPR = [5, 8]         # shank slides, spring only


def u(a):
    # unit vector along a link. a = 0 hangs straight down, + swings the foot forward
    return ca.vertcat(ca.sin(a), -ca.cos(a))


ROBOTS = ("bp2", "acx")


def load_cfg(robot="bp2", ratio=None, thigh=None, lower=None, hipx=None, family=None, act=None):
    """bp2 = the calibration copy as is. acx = our robot at full weight: each 2D limb is a diagonal PAIR of real legs,
    so limb mass, inertia, spring, rotor and motor torque all x2, torso gets the rest of [body] mass_kg"""
    if not CFG.exists():
        raise SystemExit(f"no config at {CFG}")
    c = tomllib.loads(CFG.read_text())
    if act:   # motor variant from [actuator_alt.<name>], laid over [actuator]
        if act not in c.get("actuator_alt", {}):
            raise SystemExit(f"no [actuator_alt.{act}] in acinonyx.toml")
        c["actuator"] = {**c["actuator"], **c["actuator_alt"][act]}
    p = dict(c["bp2_sag"])
    if robot == "bp2":
        return p
    if robot != "acx":
        raise SystemExit(f"robot must be one of {ROBOTS}, got {robot!r}")
    leg, a, bus, body = c["leg"], motor.derive(c["actuator"], ratio), c["bus"], c["body"]
    kb, eb = a.get("knee_belt", 1.0), a.get("knee_belt_eff", 1.0)   # knee gets extra reduction in its belt (Mini Cheetah style)
    PAIR = 2
    m_leg = leg["thigh_mass_kg"] + leg["shank_mass_kg"] + leg["toe_mass_kg"]
    m0 = body["mass_kg"] - 4 * m_leg
    if m0 <= 0:
        raise SystemExit(f"legs ({4 * m_leg:.1f} kg) weigh more than the whole robot ({body['mass_kg']} kg)")
    if a["rotor_inertia_kgm2"] <= 0:
        raise SystemExit(f"{a['name']} rotor_inertia_kgm2 not set in acinonyx.toml")
    p.update(m0=m0, I0=m0 * (body["length_m"] ** 2 + body["height_m"] ** 2) / 12,   # torso as a box, pitch axis
             L0=body["hip_x_m"], l0=0.0,
             L1=leg["thigh_m"], L2=leg["shank_m"], L3=leg["toe_m"], Ls0=leg["spring_rest_m"],
             m1=PAIR * leg["thigh_mass_kg"], m2=PAIR * leg["shank_mass_kg"], m3=PAIR * leg["toe_mass_kg"],
             I1=PAIR * p["I1"], I2=PAIR * p["I2"], I3=PAIR * p["I3"],   # [M] link inertias still BP2's until Hephaestus gives real ones
             kp=PAIR * leg["spring_k_nm"], kd=PAIR * leg["spring_c_nsm"], mu=c["contact"]["mu"],
             r1=a["ratio"], r2=a["ratio"] * kb, Im=PAIR * a["rotor_inertia_kgm2"],
             # two motors per 2D joint. report torques are pair torques, /2 per motor. per joint: hip_F knee_F hip_H knee_H
             tau_max=PAIR * a["tau_peak"] * np.array([[1.0], [kb * eb], [1.0], [kb * eb]]),
             w_max=motor.w0(a, bus["v_oc"]) * np.array([[1.0], [1 / kb], [1.0], [1 / kb]]),
             torque_curve="trapezoid", pair=PAIR)
    if hipx:   # body length sweep: hips at +-hipx, box 10 cm past each hip, same torso mass [M]
        L = 2 * hipx + 0.10
        p.update(L0=hipx, I0=m0 * (L ** 2 + body["height_m"] ** 2) / 12)
    # leg length sweep: a link keeps its cross section, so mass goes with L and inertia with L^3 [M]. body mass stays, so total moves with it
    if thigh:
        s = thigh / p["L1"]
        p.update(L1=thigh, m1=p["m1"] * s, I1=p["I1"] * s**3)
    if lower:   # knee -> foot: shank + spring rest + toe all stretch together
        s = lower / (p["L2"] + p["Ls0"] + p["L3"])
        p.update(L2=p["L2"] * s, Ls0=p["Ls0"] * s, L3=p["L3"] * s, m2=p["m2"] * s, m3=p["m3"] * s,
                 I2=p["I2"] * s**3, I3=p["I3"] * s**3)
    if family:
        p.update(fam_legs(family, PAIR, c))
    return p


def fam_legs(family, pair, c):
    """real Hephaestus legs from parts/<family>/props.toml: thigh + shank mass, COM, inertia. toe stays placeholder,
    torso = budget.py body parts (actuators, battery, frame...), so total mass is what this family would really weigh"""
    import re
    import budget
    name, *pick = family.split(":")     # light_sf1.5_ti64:thigh:shank_3mm picks which voxel size per part
    f = CFG.parent / "parts" / name / "props.toml"
    if not f.exists():
        raise SystemExit(f"no props for family {name!r} at {f}")
    raw = f.read_text()
    props = tomllib.loads(raw)
    keys = pick or ["thigh", "shank"]
    out = {}
    for k, (mi, ii, li) in zip(keys, (("m1", "I1", "l1"), ("m2", "I2", "l2"))):
        d = props.get(k)
        if not d or d.get("status") != "ok":
            raise SystemExit(f"{name} {k} isn't ok in {f}")
        sec = raw[raw.index(f"[{k}]"):]
        ax = re.search(r"through x ([\d.]+), y ([\d.]+)", sec)
        if not ax:
            raise SystemExit(f"no joint axis comment for {name} {k}")
        r = ((d["com_mm"][0] - float(ax[1])) ** 2 + (d["com_mm"][1] - float(ax[2])) ** 2) ** 0.5 / 1000
        i_axis = d.get("i_hip_kgm2", d.get("i_knee_kgm2"))
        out.update({mi: pair * d["mass_kg"], li: r, ii: pair * (i_axis - d["mass_kg"] * r * r)})
    m_leg = out["m1"] / pair + out["m2"] / pair + c["leg"]["toe_mass_kg"]
    m0 = sum(budget.body_parts(c).values())
    out.update(m0=m0, I0=m0 * (c["body"]["length_m"] ** 2 + c["body"]["height_m"] ** 2) / 12, total_kg=m0 + 4 * m_leg)
    return out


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


def energy_check(robot="bp2"):
    """no motors, no ground, no damping -> energy has to stay put. if it drifts the EOM are wrong"""
    p = dict(load_cfg(robot), kd=0.0)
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
