#budget.py  Weight budget for Acinonyx
# Adds up actuators, battery, electronics, frame and legs from acinonyx.toml [budget], prints the total and what the body box has to carry. usage: python model/budget.py
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import motor  # noqa: E402

CFG = Path(__file__).resolve().parents[1] / "acinonyx.toml"


def main():
    if not CFG.exists():
        raise SystemExit(f"no config at {CFG}")
    c = tomllib.loads(CFG.read_text())
    if "budget" not in c:
        raise SystemExit("no [budget] in acinonyx.toml")
    b, a, leg = c["budget"], motor.derive(c["actuator"]), c["leg"]
    cells = b["cells_series"] * b["cells_parallel"]
    parts = {
        f"actuators {a['n_joints']}x": a["n_joints"] * a["mass_kg"],
        f"battery {b['cells_series']}S{b['cells_parallel']}P": cells * b["cell_mass_kg"] + b["pack_extra_kg"],
        "electronics": b["electronics_kg"],
        "wiring": b["wiring_kg"],
        "frame": b["frame_kg"],
        "legs 4x (thigh, shank, toe, belt)": 4 * (leg["thigh_mass_kg"] + leg["shank_mass_kg"] + leg["toe_mass_kg"] + b["belt_kg"]),
    }
    total = sum(parts.values())
    for k, v in parts.items():
        print(f"  {k:34s} {v:6.2f} kg  {100 * v / total:4.0f}%")
    v_nom = b["cells_series"] * 3.6
    print(f"  {'total':34s} {total:6.2f} kg   (toml [body] mass_kg {c['body']['mass_kg']})")
    print(f"pack {v_nom:.0f} V nominal, {cells * 18 / 1000:.2f} kWh, ~{b['cells_parallel'] * 60 * v_nom / 1000:.1f} kW continuous")
    if abs(total - c["body"]["mass_kg"]) > 0.5:
        print(f"!! [body] mass_kg is off by {total - c['body']['mass_kg']:+.2f} kg, update it")


if __name__ == "__main__":
    main()
