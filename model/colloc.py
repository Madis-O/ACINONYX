#colloc.py  Periodic BP2 gait at 10 m/s by direct collocation (skeleton)
# 4 gait segments, N nodes each, segment times are variables, same setup as BP2 Methods + eq S1/S2. TODOs marked DECIDE are Madis's calls, they fail loud until filled. usage: python model/colloc.py [v m/s]
import sys
import casadi as ca
import numpy as np
import sagittal

N = 20          # nodes per segment
V_TARGET = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0

# DECIDE: contact sequence. which foot (0 = fore, 1 = hind) is down in each of the 4 segments.
# paper: diagonal pairs as fore + hind with a half-cycle shift, flying trot, cycle starts at hind touchdown
CONTACT = None   # e.g. [(0, 1), (0, 0), (1, 0), (0, 0)]  -> (fore down?, hind down?) per segment


def main():
    if CONTACT is None:
        raise SystemExit("DECIDE: set CONTACT in colloc.py first")
    mdl = sagittal.build()
    p, B = mdl["p"], mdl["B"]
    opti = ca.Opti()

    Ts = opti.variable(4)
    Q, QD, TAU, F = [], [], [], []
    for seg in range(4):
        Q.append(opti.variable(9, N + 1))
        QD.append(opti.variable(9, N + 1))
        TAU.append(opti.variable(4, N))
        F.append(opti.variable(4, N))          # [Fx_fore, Fy_fore, Fx_hind, Fy_hind]

    for seg in range(4):
        dt = Ts[seg] / N
        q, qd, tau, f = Q[seg], QD[seg], TAU[seg], F[seg]
        for k in range(N):
            # eq S1: trapezoid on q, implicit-ish on qd with dynamics at node k
            opti.subject_to(q[:, k + 1] - q[:, k] - dt / 2 * (qd[:, k + 1] + qd[:, k]) == 0)
            Mk = mdl["M"](q[:, k])
            rhs = B @ tau[:, k] + mdl["tp"](q[:, k], qd[:, k]) + mdl["J"](q[:, k]).T @ f[:, k]
            opti.subject_to(Mk @ (qd[:, k + 1] - qd[:, k]) / dt + mdl["C"](q[:, k], qd[:, k]) + mdl["G"](q[:, k]) - rhs == 0)

            # eq S2: stance feet stay put and push, swing feet stay up with no force
            ft = mdl["feet"](q[:, k])
            for leg in (0, 1):
                fx, fy = f[2 * leg, k], f[2 * leg + 1, k]
                if CONTACT[seg][leg]:
                    opti.subject_to(ft[2 * leg + 1] == 0)
                    opti.subject_to(ft[2 * leg] == mdl["feet"](q[:, 0])[2 * leg])
                    opti.subject_to(fy >= 0)
                    opti.subject_to(opti.bounded(-p["mu"] * fy, fx, p["mu"] * fy))
                else:
                    opti.subject_to(ft[2 * leg + 1] >= 0)
                    opti.subject_to(f[2 * leg:2 * leg + 2, k] == 0)

            # torque-speed trapezoid, same shape as Mac's clip
            w = qd[sagittal.ACT, k]
            opti.subject_to(tau[:, k] <= ca.fmin(p["tau_max"], p["tau_max"] * (1 - w / p["w_max"])))
            opti.subject_to(tau[:, k] >= ca.fmax(-p["tau_max"], p["tau_max"] * (-1 - w / p["w_max"])))

        # segments join up. DECIDE: touchdown impact map (eq 8) at segment starts, or let the spring eat it
        if seg < 3:
            opti.subject_to(Q[seg + 1][:, 0] == q[:, N])
            opti.subject_to(QD[seg + 1][:, 0] == qd[:, N])

    # periodic (all but x) + task: average speed V_TARGET
    opti.subject_to(Q[3][1:, N] == Q[0][1:, 0])
    opti.subject_to(QD[3][:, N] == QD[0][:, 0])
    opti.subject_to(Q[0][0, 0] == 0)
    opti.subject_to(Q[3][0, N] == V_TARGET * ca.sum1(Ts))
    opti.subject_to(opti.bounded(0.02, Ts, 0.3))

    # DECIDE: cost. paper eq 11 = power + torque/force load + smoothness, weights not published
    raise SystemExit("DECIDE: write the cost (eq 11) and the initial guess, then opti.solve()")


if __name__ == "__main__":
    main()
