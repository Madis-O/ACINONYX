#sizing.py  Froude + BP2 scaling numbers for Acinonyx
# Reads acinonyx.toml, prints target Fr, BP2 scaled to other hip heights, actuator mass share and tau*w0/4 per joint. usage: python model/sizing.py
import tomllib
from pathlib import Path

G = 9.81
CFG = Path(__file__).resolve().parents[1] / "acinonyx.toml"


def fr(v, h):
    return v * v / (G * h)


def main():
    if not CFG.exists():
        raise SystemExit(f"no config at {CFG}")
    c = tomllib.loads(CFG.read_text())
    t, bp, a, bus, body = c["target"], c["bp2"], c["actuator"], c["bus"], c["body"]

    fr_bp = fr(bp["v_ms"], bp["hip_h_m"])
    print(f"target tier {t['tier']}: {t['v_goal_ms']} m/s at h {t['hip_h_m']} m -> Fr {fr(t['v_goal_ms'], t['hip_h_m']):.1f}")
    print(f"BP2: {bp['v_ms']} m/s at h {bp['hip_h_m']} m -> Fr {fr_bp:.1f}")

    # froude grid, same as the bible table
    hs = [0.45, 0.55, 0.65, 0.75, 0.90]
    print("\nFr grid   v \\ h " + "".join(f"{h:>7.2f}" for h in hs))
    for v in [11, 13.5, 15, 20, 26]:
        print(f"           {v:>5}" + "".join(f"{fr(v, h):>7.1f}" for h in hs))

    # BP2 at constant Fr. dynamic similarity: mass s^3, torque s^4, joint speed s^-0.5
    act_m = a["n_joints"] * a["mass_kg"]
    print(f"\nBP2 scaled at Fr {fr_bp:.1f}, {a['n_joints']}x {a['name']} = {act_m:.2f} kg")
    print("   h m |  v m/s | mass kg | tau Nm | w rad/s | act % mass")
    for h in [0.45, 0.55, 0.65]:
        s = h / bp["hip_h_m"]
        m = bp["mass_kg"] * s**3
        print(f"  {h:.2f} | {(fr_bp * G * h) ** 0.5:6.2f} | {m:7.1f} | {bp['tau_nm'] * s**4:6.1f} | "
              f"{bp['w_rads'] * s**-0.5:7.1f} | {100 * act_m / m:5.0f}%")

    # actuator at the actual bus. w0 scales with voltage [M]
    w0 = a["w_noload_48"] * bus["v_oc"] / a["v_nominal"]
    if not a["v_min"] <= bus["v_oc"] <= a["v_max"]:
        raise SystemExit(f"bus {bus['v_oc']} V is outside {a['name']} range {a['v_min']}-{a['v_max']} V")
    print(f"\n{a['name']} at {bus['v_oc']:.0f} V: w0 {w0:.1f} rad/s, tau*w0/4 {a['tau_peak'] * w0 / 4:.0f} W per joint, "
          f"{a['n_joints'] * a['tau_peak'] * w0 / 4:.0f} W all joints")
    print(f"actuators {act_m:.2f} kg = {100 * act_m / body['mass_kg']:.0f}% of {body['mass_kg']} kg body")


if __name__ == "__main__":
    main()
