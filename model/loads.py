#loads.py  Leg loads out of the 2D top-speed stride, for Hephaestus
# Takes a colloc solution, splits pair forces back to one leg, finds the worst moments (peak ground force, peak knee torque) and puts them in the thigh frame. writes out/loads.toml.
# usage: python model/loads.py out/colloc_acx_..._top.npy
import sys
from pathlib import Path
import numpy as np

import sagittal

OUT = Path(__file__).resolve().parents[1] / "out" / "loads.toml"
LEGS = {"fore": (0, 3, 4, 0), "hind": (2, 6, 7, 2)}   # F column start, hip idx, knee idx, TAU row start


def stack(r):
    q = np.hstack([x[:, :-1] for x in r["Q"]])
    return q, np.hstack(r["F"]), np.hstack(r["TAU"])


def to_thigh(f, th, hip):
    """world (x fwd, y up) force -> thigh frame (along thigh pointing to knee, normal). thigh angle a1 = pitch + hip, 0 = hanging down"""
    a1 = th + hip
    along = np.array([np.sin(a1), -np.cos(a1)])
    normal = np.array([np.cos(a1), np.sin(a1)])
    return float(f @ along), float(f @ normal)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python model/loads.py <colloc solution .npy>")
    r = np.load(sys.argv[1], allow_pickle=True).item()
    pair = 2   # 2D limb = diagonal pair, colloc forces + torques are per pair
    q, F, TAU = stack(r)
    lines = [f"# from {Path(sys.argv[1]).name}, v {r['v']:.2f} m/s. per ONE leg (pair / 2). thigh frame: along = hip -> knee, normal = forward-ish",
             "# quasi-static: knee pin carries the ground force (shank + toe are light), knee torque comes back as a moment [M]"]
    for name, (fc, ih, ik, tr) in LEGS.items():
        f = F[fc:fc + 2] / pair
        mag = np.hypot(f[0], f[1])
        k_grf = int(np.argmax(mag))
        tau_k = TAU[tr + 1] / pair
        k_tau = int(np.argmax(np.abs(tau_k)))
        for tag, k in (("peak_grf", k_grf), ("peak_knee_tau", k_tau)):
            fa, fn = to_thigh(f[:, k], q[2, k], q[ih, k])
            lines += [f"\n[{name}.{tag}]",
                      f"grf_world_n = [{f[0, k]:.1f}, {f[1, k]:.1f}]   # |F| {mag[k]:.0f} N = {mag[k] / (sagittal.G0 * 36 / 4):.1f}x a quarter of 36 kg",
                      f"knee_force_thigh_n = [{fa:.1f}, {fn:.1f}]   # along, normal",
                      f"knee_tau_nm = {tau_k[k]:.1f}",
                      f"hip_tau_nm = {TAU[tr, k] / pair:.1f}",
                      f"hip_deg = {np.degrees(q[ih, k]):.1f}",
                      f"knee_deg = {np.degrees(q[ik, k]):.1f}"]
        print(f"{name}: peak |GRF| {mag[k_grf]:.0f} N per leg, peak knee torque {abs(tau_k[k_tau]):.0f} Nm per leg")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
