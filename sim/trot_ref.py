#trot_ref.py  Flying trot reference for Acinonyx, from the 2D colloc solution
# 2D fore/hind limb -> 4 legs: left side copies the 2D gait, right side is the same thing half a cycle later, so FR+RL and FL+RR land together. checks the kinematics vs the 2D model, then plays it open loop in MuJoCo.
# run from ACINONYX/: uv run --project ../IsaacLab --extra importers python sim/trot_ref.py [out/colloc_acx_top.npy]
import sys
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acx  # noqa: E402

SRC = HERE.parent / "out" / "colloc_acx_top.npy"
FORE, HIND = (3, 4), (6, 7)   # hip, knee index in the 2D q


def knots(r):
    """stack the 4 segments into one cycle: time + q per knot, last knot of each segment dropped (it's the next one's first)"""
    t0, ts, qs = 0.0, [], []
    for s, T in enumerate(np.atleast_1d(r["T"])):
        q = np.asarray(r["Q"][s])
        n = q.shape[1] - 1
        ts.append(t0 + T * np.arange(n) / n)
        qs.append(q[:, :n])
        t0 += T
    return np.concatenate(ts), np.concatenate(qs, axis=1), t0


def ref_fn(r):
    """returns period + f(t) -> 8 joint targets in acx.JOINTS order (FL FR RL RR, hip knee each)"""
    t, q, period = knots(r)
    tt = np.append(t, period)
    qq = np.concatenate([q, q[:, :1]], axis=1)   # wrap: periodic

    def at(tq, idx):
        tq = tq % period
        return np.array([np.interp(tq, tt, qq[i]) for i in idx])

    def f(time):
        half = time + period / 2
        return np.concatenate([at(time, FORE), at(half, FORE), at(time, HIND), at(half, HIND)])
    return period, f


def kin_check(r):
    """MuJoCo foot vs 2D toe, hip frame, torso level, slide at rest. catches sign / length mixups before anything runs"""
    m = mujoco.MjModel.from_xml_string(acx.mjcf())
    d = mujoco.MjData(m)
    t, q, _ = knots(r)
    L = acx.UPPER, acx.LOWER
    worst = 0.0
    for k in range(0, q.shape[1], 5):
        for leg, (ih, ik) in (("FL", FORE), ("RL", HIND)):
            a1, a2 = q[ih, k], q[ih, k] + q[ik, k]
            want = np.array([L[0] * np.sin(a1) + L[1] * np.sin(a2), -L[0] * np.cos(a1) - L[1] * np.cos(a2)])
            d.qpos[:] = 0
            d.qpos[3] = 1   # identity quat
            d.qpos[m.joint(f"{leg}_hip").qposadr] = q[ih, k]
            d.qpos[m.joint(f"{leg}_knee").qposadr] = q[ik, k]
            mujoco.mj_kinematics(m, d)
            hip = d.xpos[m.body(f"{leg}_thigh").id]
            foot = d.geom_xpos[m.geom(f"{leg}_foot").id]
            got = np.array([foot[0] - hip[0], foot[2] - hip[2]])
            worst = max(worst, np.abs(got - want).max())
    print(f"kinematics: worst foot mismatch MuJoCo vs 2D {worst * 1000:.2f} mm")
    if worst > 2e-3:
        raise SystemExit("MuJoCo leg doesn't match the 2D leg, fix signs/lengths before training on this")


def play(r, cycles=6):
    """PD-track the reference open loop, start at the 2D forward speed. no balance, so it WILL fall: question is how long + how fast"""
    period, f = ref_fn(r)
    m, d = acx.load(drop=0.0)
    q0 = f(0.0)
    for j, name in enumerate(acx.JOINTS):
        d.qpos[m.joint(name).qposadr] = q0[j]
    d.qvel[0] = r["v"]
    mujoco.mj_forward(m, d)
    body, v_bus = m.body("body").id, acx.BUS["v_oc"]
    act = [m.actuator(n).id for n in acx.JOINTS]
    tgt = np.zeros(m.nu)
    steps, t_fall = int(cycles * period / m.opt.timestep), None
    sat = 0
    for i in range(steps):
        tgt[act] = f(d.time)
        v_bus = acx.drive(m, d, tgt, v_bus)
        cmd = acx.KP * (tgt - d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]])
        sat += np.count_nonzero(np.abs(d.ctrl) < 0.98 * np.abs(cmd))
        mujoco.mj_step(m, d)
        z, up = d.xpos[body][2], d.xmat[body][8]
        if t_fall is None and (z < 0.25 or up < 0.5):
            t_fall = d.time
            break
    t_end = d.time
    print(f"open loop: period {period:.3f} s, target {r['v']:.1f} m/s. ran {t_end:.2f} s ({t_end / period:.1f} strides), "
          f"x {d.qpos[0]:.2f} m -> avg {d.qpos[0] / t_end:.2f} m/s, "
          f"{'fell at %.2f s' % t_fall if t_fall else 'still up'}, torque clipped {100 * sat / max(1, i + 1) / m.nu:.0f}% of joint-steps")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    if not src.exists():
        raise SystemExit(f"no colloc solution at {src}, run: .venv/Scripts/python model/colloc.py acx sweep 4 1 8")
    r = np.load(src, allow_pickle=True).item()
    kin_check(r)
    play(r)
