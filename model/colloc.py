#colloc.py  Periodic BP2 gait by direct collocation, copy mode + speed mode
# 4 segments (hind pair down, flight, fore pair down, flight), impact map at touchdown, BP2 eq S1/S2/11. usage: python model/colloc.py [v m/s, default 10] | python model/colloc.py sweep [start] [step]
import sys
from pathlib import Path
import casadi as ca
import numpy as np
import sagittal

N = 20                      # nodes per segment
# (fore down?, hind down?) per segment. legs are the two diagonal pairs, cycle starts at right hind touchdown (paper)
CONTACT = [(0, 1), (0, 0), (1, 0), (0, 0)]
T_GUESS = [0.06, 0.08, 0.06, 0.08]   # s, stance / flight. ~3.6 Hz stride, cheetah goes up to 4 (Hudson 2012)
Y0 = 0.40                   # torso height guess, legs are 0.5 m. 0.45 started the leg at full reach and ipopt got stuck there
OUT = Path(__file__).resolve().parents[1] / "out"

# [M] joint ranges, paper doesn't give them. knee behind like Mac, spring travel 4 cm
Q_LO = [-ca.inf, 0.25, -0.5, -1.8, -2.6, 0.0, -1.8, -2.6, 0.0]
Q_HI = [ca.inf, 0.8, 0.5, 1.8, -0.05, 0.04, 1.8, -0.05, 0.04]


def ik(dx, dy, a, b):
    """hip + knee angle that put the foot at (dx, dy) from the hip. knee behind, reach clamped"""
    d = min(np.hypot(dx, dy), 0.98 * (a + b))
    k = -np.arccos(np.clip((d * d - a * a - b * b) / (2 * a * b), -1, 1))
    return np.arctan2(dx, -dy) - np.arctan2(b * np.sin(k), a + b * np.cos(k)), k


def guess(v, p, mass):
    """torso slides at v. stance foot sits still under the hip's mid-stance spot, swing foot arcs to the next one. IK for the angles"""
    st, fl = min(0.12, 0.3 / v), 0.08            # stance ~0.3 m of ground, [M]
    Tg = [st, fl, st, fl]
    T = sum(Tg)
    t0 = np.concatenate([[0], np.cumsum(Tg)])
    a, b = p["L1"], p["L2"] + p["L3"]
    Qs, QDs, Fs = [], [], []
    for s in range(4):
        t = t0[s] + np.linspace(0, Tg[s], N + 1)
        q = np.zeros((9, N + 1))
        q[0], q[1] = v * t, Y0
        for (ih, ik_, sx, td) in ((6, 7, -1, 0.0), (3, 4, 1, t0[2])):   # hind lands at 0, fore at seg 2
            for j, tj in enumerate(t):
                tau = (tj - td) % T
                c = np.floor((tj - td) / T)
                xf = v * (td + c * T + st / 2) + sx * p["L0"]          # this stance's foot spot
                if tau < st - 1e-9:
                    fx, fy = xf, 0.0
                else:
                    u_ = (tau - st) / (T - st)
                    fx = xf + v * T * (0.5 - 0.5 * np.cos(np.pi * u_))
                    fy = 0.08 * np.sin(np.pi * u_)
                q[ih, j], q[ik_, j] = ik(fx - (q[0, j] + sx * p["L0"]), fy - Y0, a, b)
        f = np.zeros((4, N))
        leg = [l for l in (0, 1) if CONTACT[s][l]]
        for l in leg:
            f[2 * l + 1] = mass * sagittal.G0 * T / (2 * st)
        Qs.append(q)
        QDs.append(np.gradient(q, t, axis=1))
        Fs.append(f)
    return {"Q": Qs, "QD": QDs, "T": Tg, "F": Fs}


def solve(v, ws=None, verbose=True):
    mdl = sagittal.build()
    p, B = mdl["p"], mdl["B"]
    Fbar = mdl["mass"] * sagittal.G0
    opti = ca.Opti()
    Ts = opti.variable(4)
    Q = [opti.variable(9, N + 1) for _ in range(4)]
    QD = [opti.variable(9, N + 1) for _ in range(4)]
    TAU = [opti.variable(4, N) for _ in range(4)]
    F = [opti.variable(4, N) for _ in range(4)]     # [Fx_fore, Fy_fore, Fx_hind, Fy_hind]
    cost = 0

    for s in range(4):
        dt = Ts[s] / N
        q, qd, tau, f = Q[s], QD[s], TAU[s], F[s]
        for k in range(N + 1):
            opti.subject_to(opti.bounded(Q_LO, q[:, k], Q_HI))
            opti.subject_to(opti.bounded(-p["w_max"], qd[sagittal.ACT, k], p["w_max"]))
            ft = mdl["feet"](q[:, k])
            for leg in (0, 1):
                if CONTACT[s][leg]:   # eq S2 stance: foot pinned on the ground
                    opti.subject_to(ft[2 * leg + 1] == 0)
                    if k > 0:   # at k = 0 this is 0 == 0, a dead row that wrecks ipopt
                        opti.subject_to(ft[2 * leg] == mdl["feet"](q[:, 0])[2 * leg])
                else:
                    opti.subject_to(ft[2 * leg + 1] >= 0)
        for k in range(N):
            # eq S1 dynamics
            opti.subject_to(q[:, k + 1] - q[:, k] - dt / 2 * (qd[:, k + 1] + qd[:, k]) == 0)
            rhs = B @ tau[:, k] + mdl["tp"](q[:, k], qd[:, k]) + mdl["J"](q[:, k]).T @ f[:, k]
            # times dt so Ts isn't in a denominator, ipopt hated that
            opti.subject_to(mdl["M"](q[:, k]) @ (qd[:, k + 1] - qd[:, k])
                            + dt * (mdl["C"](q[:, k], qd[:, k]) + mdl["G"](q[:, k]) - rhs) == 0)
            for leg in (0, 1):
                fx, fy = f[2 * leg, k], f[2 * leg + 1, k]
                if CONTACT[s][leg]:
                    opti.subject_to(fy >= 0)
                    opti.subject_to(opti.bounded(-p["mu"] * fy, fx, p["mu"] * fy))
                else:
                    opti.subject_to(f[2 * leg:2 * leg + 2, k] == 0)
            # torque-speed trapezoid, same shape as Mac's clip
            w = qd[sagittal.ACT, k]
            # split in 4 linear bounds, fmin/fmax kinks made ipopt choke
            opti.subject_to(opti.bounded(-p["tau_max"], tau[:, k], p["tau_max"]))
            opti.subject_to(tau[:, k] <= p["tau_max"] * (1 - w / p["w_max"]))
            opti.subject_to(tau[:, k] >= p["tau_max"] * (-1 - w / p["w_max"]))
            # eq 11, all weights 1 (paper doesn't publish them). joint side = motor side, the r's cancel
            cost += ca.sumsqr(w * tau[:, k] / (p["w_max"] * p["tau_max"]))
            cost += ca.sumsqr(tau[:, k] / p["tau_max"]) + ca.sumsqr(f[:, k] / Fbar)
            if k > 0:
                cost += ca.sumsqr((tau[:, k] - tau[:, k - 1]) / p["tau_max"]) + ca.sumsqr((f[:, k] - f[:, k - 1]) / Fbar)

    # segment joins. landing segment gets the impact map (eq 8): M dqd = J^T Lambda, landing foot stops dead
    for s in range(4):
        prv = (s - 1) % 4
        q_pre, qd_pre = Q[prv][:, N], QD[prv][:, N]
        if s == 0:   # wrap around: periodic in everything but x, which must have moved v * T
            opti.subject_to(Q[0][1:, 0] == q_pre[1:])
            opti.subject_to(Q[0][0, 0] == 0)
            opti.subject_to(q_pre[0] == v * ca.sum1(Ts))
        else:
            opti.subject_to(Q[s][:, 0] == q_pre)
        lands = [leg for leg in (0, 1) if CONTACT[s][leg] and not CONTACT[prv][leg]]
        if not lands:
            opti.subject_to(QD[s][:, 0] == qd_pre)
            continue
        Jq = mdl["J"](Q[s][:, 0])
        rows = sum(([2 * leg, 2 * leg + 1] for leg in lands), [])
        lam = opti.variable(len(rows))
        opti.subject_to(mdl["M"](Q[s][:, 0]) @ (QD[s][:, 0] - qd_pre) == Jq[rows, :].T @ lam)
        opti.subject_to(Jq[rows, :] @ QD[s][:, 0] == 0)
        for i in range(0, len(rows), 2):
            opti.subject_to(lam[i + 1] >= 0)
            opti.subject_to(opti.bounded(-p["mu"] * lam[i + 1], lam[i], p["mu"] * lam[i + 1]))

    # eq 11 sums per node with no dt, so long segments are free and it found 1.5 Hz hops with 0.3 s flights.
    # [M] fence it with animal numbers: stride 2-4 Hz, flight <= 0.15 s (Hudson 2012, cheetah up to 4 Hz, swing ~0.2 s)
    opti.subject_to(opti.bounded(0.01, Ts, 0.15))
    opti.subject_to(opti.bounded(0.25, ca.sum1(Ts), 0.5))
    opti.minimize(cost)

    g = ws or guess(v, p, mdl["mass"])
    opti.set_initial(Ts, g["T"])
    for s in range(4):
        opti.set_initial(Q[s], g["Q"][s])
        opti.set_initial(QD[s], g["QD"][s])
        opti.set_initial(F[s], g["F"][s])
        if "TAU" in g:
            opti.set_initial(TAU[s], g["TAU"][s])
    opti.solver("ipopt", {"print_time": 0}, {"max_iter": 3000, "print_level": 5 if verbose else 0,
                                              "mu_strategy": "adaptive",
                                              # feasible but still polishing the cost used to count as fail. constraints stay tight
                                              "acceptable_tol": 1e-2, "acceptable_iter": 15,
                                              "acceptable_constr_viol_tol": 1e-5})
    try:
        sol = opti.solve()
    except RuntimeError as e:
        return None, str(e)
    val = sol.value
    return {"Q": [val(x) for x in Q], "QD": [val(x) for x in QD], "TAU": [val(x) for x in TAU],
            "F": [val(x) for x in F], "T": val(Ts), "v": v}, None


def report(r):
    """acceptance numbers: torque vs trapezoid, hip own inertia term, coupling sign, C_y vs gravity"""
    mdl = sagittal.build()
    p = mdl["p"]
    T = float(np.sum(r["T"]))
    print(f"\nv {r['v']:.2f} m/s, full cycle T {T:.3f} s ({1 / T:.2f} Hz), segments {np.round(r['T'], 3)}")
    tau = np.hstack(r["TAU"])
    w = np.hstack([qd[sagittal.ACT, :-1] for qd in r["QD"]])
    hi = np.minimum(p["tau_max"], p["tau_max"] * (1 - w / p["w_max"]))
    for i, n in enumerate(["hip_F", "knee_F", "hip_H", "knee_H"]):
        print(f"  {n:7s} peak |tau| {np.abs(tau[i]).max():6.1f} Nm, peak |w| {np.abs(w[i]).max():5.1f} rad/s, "
              f"at limit {100 * np.mean(np.isclose(tau[i], hi[i], atol=1.0) | (tau[i] < -p['tau_max'] + 1)):4.0f}% of nodes")

    # decomposition at both hips: M_ii qdd_i (own) vs sum_j M_ij qdd_j (coupling)
    rows, ts = [], []
    t0 = np.concatenate([[0], np.cumsum(r["T"])])
    for s in range(4):
        dt = r["T"][s] / N
        for k in range(N):
            q, qd = r["Q"][s][:, k], r["QD"][s][:, k]
            qdd = (r["QD"][s][:, k + 1] - qd) / dt
            M = np.array(mdl["M"](q))
            Cy = float(mdl["C"](q, qd)[1])
            rows.append((M, qdd, r["TAU"][s][:, k], Cy))
            ts.append((t0[s] + k * dt) / T)
    # M_ii qdd_i = tau - sum_j M_ij qdd_j - ... so the coupling helps the motor when -sum_j M_ij qdd_j has the motor's sign
    for name, j, a in (("hip_H", 6, 2), ("hip_F", 3, 0)):
        own = np.array([M[j, j] * qdd[j] for M, qdd, _, _ in rows])
        cpl = -np.array([M[j] @ qdd - M[j, j] * qdd[j] for M, qdd, _, _ in rows])
        act = np.array([t[a] for _, _, t, _ in rows])
        k = int(np.argmax(np.abs(own)))
        print(f"  {name}: own inertia peak {own[k]:+7.1f} Nm at t = {ts[k]:.2f} T, motor {act[k]:+7.1f}, "
              f"coupling supplies {cpl[k]:+7.1f} -> helps the motor: {np.sign(cpl[k]) == np.sign(act[k])}")
    cy = np.array([c for *_, c in rows])
    print(f"  C along y peaks at {np.abs(cy).max() / (mdl['mass'] * sagittal.G0):.2f}x gravity (paper 1.19x)")


def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "sweep":
        v = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
        step = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
        ws, best = None, None
        while True:
            r, err = solve(v, ws, verbose=False)
            if r is None:
                why = err.split("return_status is")[-1].strip() if "return_status" in err else err.splitlines()[-1][:80]
                print(f"{v:.2f} m/s: failed, ipopt says {why}")
                break
            print(f"{v:.2f} m/s: ok, T {np.sum(r['T']):.3f} s")
            best, ws, v = r, r, v + step
        if best is None:
            raise SystemExit("not even the start speed solves")
        report(best)
        np.save(OUT / "colloc_top.npy", best, allow_pickle=True)
        return
    v = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    r, err = solve(v)
    if r is None:
        raise SystemExit(f"no solution at {v} m/s: {err}")
    report(r)
    np.save(OUT / f"colloc_{v:.1f}.npy", r, allow_pickle=True)


if __name__ == "__main__":
    main()
