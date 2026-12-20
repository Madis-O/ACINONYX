#budget.py  Weight budget for Acinonyx
# Adds up actuators, battery, electronics, frame and legs from acinonyx.toml [budget], prints the total and what the body box has to carry. usage: python model/budget.py
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import motor  # noqa: E402

CFG = Path(__file__).resolve().parents[1] / "acinonyx.toml"


def body_parts(c):
    """everything but the leg links: rides in the 2D torso"""
    b, a = c["budget"], motor.derive(c["actuator"])
    cells = b["cells_series"] * b["cells_parallel"]
    return {f"actuators {a['n_joints']}x": a["n_joints"] * a["mass_kg"],
            f"battery {b['cells_series']}S{b['cells_parallel']}P": cells * b["cell_mass_kg"] + b["pack_extra_kg"],
            "electronics": b["electronics_kg"], "wiring": b["wiring_kg"], "frame": b["frame_kg"],
            "belts 4x": 4 * b["belt_kg"], "ab/ad links 4x": 4 * b["abad_link_kg"]}


def main():
    if not CFG.exists():
        raise SystemExit(f"no config at {CFG}")
    c = tomllib.loads(CFG.read_text())
    if "budget" not in c:
        raise SystemExit("no [budget] in acinonyx.toml")
    b, a, leg = c["budget"], motor.derive(c["actuator"]), c["leg"]
    cells = b["cells_series"] * b["cells_parallel"]
    parts = body_parts(c)
    parts["legs 4x (thigh, shank, toe)"] = 4 * (leg["thigh_mass_kg"] + leg["shank_mass_kg"] + leg["toe_mass_kg"])
    total = sum(parts.values())
    for k, v in parts.items():
        print(f"  {k:34s} {v:6.2f} kg  {100 * v / total:4.0f}%")
    v_nom = b["cells_series"] * 3.6
    print(f"  {'total':34s} {total:6.2f} kg   (toml [body] mass_kg {c['body']['mass_kg']})")
    print(f"pack {v_nom:.0f} V nominal, {cells * b['cell_wh'] / 1000:.2f} kWh, ~{b['cells_parallel'] * b['cell_cont_a'] * v_nom / 1000:.1f} kW continuous")
    # packaging: ab/ad actuators lie along x inside the torso, left + right side by side. hip + knee actuators stack
    # outboard on the hip axis (knee inboard, belt down the thigh), thigh outboard of that
    hip_y = b["act_od_m"] / 2 + 0.01                     # 2 cm gap between the left and right ab/ad
    abad = 2 * b["act_len_m"] + 0.015                    # two actuators + thigh hub half width
    mods, (ml, mw, mh) = cells // b["module_s"], b["module_m"]  # 6S packs lying in a row along the body
    print(f"packaging: hip_y {hip_y:.3f} m, abad_offset {abad:.3f} m, torso >= {2 * (hip_y + b['act_od_m'] / 2):.2f} m wide, "
          f"leg planes {2 * (hip_y + abad):.2f} m apart, pack {mods} x {b['module_s']}S modules, 2 wide = {mods / 2 * ml:.3f} x {2 * mw:.3f} x {mh} m")
    if abs(total - c["body"]["mass_kg"]) > 0.5:
        print(f"!! [body] mass_kg is off by {total - c['body']['mass_kg']:+.2f} kg, update it")


if __name__ == "__main__":
    main()
