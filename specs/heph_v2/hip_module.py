#hip_module.py  Writes heph_v2/hip_module.toml, the printed block that holds both ab/ad actuators of one body end
# loads come from out/loads.toml peaks (x2.5), turned into ring + flange forces per actuator. rerun after changing a number here.
# run: python specs/heph_v2/hip_module.py  ->  specs/heph_v2/hip_module.toml

from pathlib import Path

SF = 2.5
# per leg, 19.25 m/s, out/loads.toml. fore = +x world, up = +z
FORE = (159.0 * SF, 713.2 * SF)    # fore.peak_grf
HIND = (204.9 * SF, 695.1 * SF)    # hind.peak_grf
HIP_TAU = 43.0 * SF                # worst hip torque, the only pitch moment that crosses the hip joint
ABAD_MAX = 114.5 * SF              # ab/ad actuator peak, roll the body ever sees from one leg
SIDE = 0.3                         # sideways guess, 0.3 x vertical [M]

# module frame (mm): x 0 = inboard face (battery side), 96 = end face where the ab/ad link bolts on.
# y 0..240 = full body width, centre line at 120. z 0 = floor panel, 120 = lid.
L, W, H = 96.0, 240.0, 120.0
Y_ACT = {"L": 180.0, "R": 60.0}    # ab/ad axes 60 off the centre line, L = +y side
Z_ACT = 60.0
X_RING, X_FLANGE = 91.5, 12.0      # support ring at the nose, flange ring at the back of the actuator
ARM = X_RING - X_FLANGE            # 79.5, the couple the radial loads make between ring and flange
HIP_X = 0.062 + (L - X_RING) / 1000   # hip axis is 62 past the end face, 66.5 past the ring (m)
LAT = 0.165                        # ab/ad axis to thigh plane (budget.py)
HIP_H = 0.565                      # foot under the ab/ad axis


def actuator_loads(fx, fz, fy=0.0):
    """leg force at the thigh plane -> (ring force, flange force, flange moment) for the L actuator, N and N m"""
    # roll: whatever the ab/ad holds, capped at its peak. foot is LAT outboard and HIP_H down
    mx = max(-ABAD_MAX, min(ABAD_MAX, LAT * fz + HIP_H * fy))
    # pitch at the ring: hip motor torque (worst sign) + the vertical load hanging HIP_X past the ring
    my = -HIP_X * fz - HIP_TAU
    # yaw at the ring: fore-aft load LAT outboard + side load HIP_X out
    mz = HIP_X * fy - LAT * fx
    # flange takes the couple, ring takes the rest of the radial load. axial + roll go into the flange bolts
    qz, qy = my / (ARM / 1000), -mz / (ARM / 1000)
    ring = (0.0, fy - qy, fz - qz)
    flange = (fx, qy, qz)
    return ring, flange, (mx, 0.0, 0.0)


def mirror(ring, flange, mom):
    """same load on the R actuator: y flips on forces, x and z flip on moments"""
    f = lambda v: (v[0], -v[1], v[2])
    return f(ring), f(flange), (-mom[0], mom[1], -mom[2])


def fmt(v):
    return "[" + ", ".join(f"{x:.1f}" for x in v) + "]"


def load_rows(group, side, ring, flange, mom, why):
    y = Y_ACT[side]
    return f"""
# {why}
[[loads]]
name = "{group}_{side}_ring"
group = "{group}"
region = "bore"
center_mm = [{X_RING}, {y}, {Z_ACT}]
axis = "x"
radius_mm = 46.5
spans_mm = [[87.0, 96.0]]
force_n = {fmt(ring)}

[[loads]]
name = "{group}_{side}_flange"
group = "{group}"
region = "bore"
center_mm = [{X_FLANGE}, {y}, {Z_ACT}]
axis = "x"
radius_mm = 30.0
spans_mm = [[6.0, 18.0]]
force_n = {fmt(flange)}
moment_nm = {fmt(mom)}
"""


def main():
    fore = actuator_loads(*FORE)
    hind = actuator_loads(-HIND[0], HIND[1])   # rear module is the same part turned 180, hind push points inboard
    side_out = actuator_loads(-HIND[0], HIND[1], SIDE * HIND[1])
    side_in = actuator_loads(-HIND[0], HIND[1], -SIDE * HIND[1])

    loads = "".join([
        load_rows("trot_front", "L", *fore, "front leg at peak ground force, other leg in the air (trot / gallop lead)"),
        load_rows("trot_rear", "L", *hind, "same part at the rear, hind push points inboard"),
        load_rows("bound_front", "L", *fore, "bound: both front legs land together"),
        load_rows("bound_front", "R", *mirror(*fore), "bound, the other side"),
        load_rows("bound_rear", "L", *hind, "bound at the rear"),
        load_rows("bound_rear", "R", *mirror(*hind), "bound at the rear, other side"),
        load_rows("side_out", "L", *side_out, f"hind stance + {SIDE} x vertical pushing the foot outboard [M]"),
        load_rows("side_in", "L", *side_in, "same but pushed inboard"),
    ])

    regions = ""
    for side, y in Y_ACT.items():
        regions += f"""
[[keep_out]]
name = "actuator_{side}"
shape = "cylinder"
center_mm = [57.0, {y}, {Z_ACT}]
axis = "x"
radius_mm = 46.5
length_mm = 78.0

# cables through the middle of the flange into the battery bay
[[keep_out]]
name = "cable_bore_{side}"
shape = "cylinder"
center_mm = [9.0, {y}, {Z_ACT}]
axis = "x"
radius_mm = 30.0
length_mm = 18.0

[[keep_in]]
name = "flange_{side}"
shape = "cylinder"
center_mm = [{X_FLANGE}, {y}, {Z_ACT}]
axis = "x"
radius_mm = 42.0
inner_radius_mm = 30.1
length_mm = 12.0

[[keep_in]]
name = "support_ring_{side}"
shape = "cylinder"
center_mm = [{X_RING}, {y}, {Z_ACT}]
axis = "x"
radius_mm = 54.0
inner_radius_mm = 46.6
length_mm = 9.0
"""

    toml = f"""# heph_v2 hip_module  Acinonyx hip module, printed Scalmalloy, loads x2.5, target SF >= 1 on these
# GENERATED by hip_module.py, edit that and rerun. one block holds both ab/ad actuators of a body end, 2 on the robot (rear = turned 180 about z)
# x 0 = inboard face (battery side), 96 = end face. y = full body width, centre line at 120. z 0 = floor panel, 120 = lid.
# actuators 92 OD x 75 along x at y 60 / 180, z 60: flange ring r 30..42 at x 6..18, support ring r 46.6..54 at the nose.
# sits in a carbon tub: floor panel + 2 side panels bolt to it along 24 wide bands, lid on top comes off and holds nothing.
# pitch that reaches the body is the hip motor torque, not Fx x hip height (the hip joint can't pass a moment about its own axis).
# roll capped at the ab/ad peak. ring/flange split: radial couple over the {ARM} between them, axial + roll in the flange.

[meta]
name = "acx-hip-module-v2"

[design_space]
length_mm = {L}
height_mm = {W}
width_mm = {H}
voxel_mm = 3.0

# 3D Systems Scalmalloy sheet: yield 490, 2.67 g/cc. E 70 GPa from memory [M]
[material]
name = "Scalmalloy"
E_mpa = 70000.0
nu = 0.33
yield_mpa = 490.0

# floor panel bands along both sides
[boundary]
fixed_face = "z_min"
box_min_mm = [0.0, 0.0, 0.0]
box_max_mm = [{L}, 24.0, 0.0]

[[extra_boundaries]]
fixed_face = "z_min"
box_min_mm = [0.0, {W - 24}, 0.0]
box_max_mm = [{L}, {W}, 0.0]

# side panels, bottom and top band each side
[[extra_boundaries]]
fixed_face = "y_min"
box_min_mm = [0.0, 0.0, 0.0]
box_max_mm = [{L}, 0.0, 24.0]

[[extra_boundaries]]
fixed_face = "y_min"
box_min_mm = [0.0, 0.0, {H - 24}]
box_max_mm = [{L}, 0.0, {H}]

[[extra_boundaries]]
fixed_face = "y_max"
box_min_mm = [0.0, {W}, 0.0]
box_max_mm = [{L}, {W}, 24.0]

[[extra_boundaries]]
fixed_face = "y_max"
box_min_mm = [0.0, {W}, {H - 24}]
box_max_mm = [{L}, {W}, {H}]
{loads}{regions}
[optimize]
optimizer = "mma"
objective = "min_compliance"
volume_fraction = 0.09
# v2: filter radius 12 = 4 voxels + robust projection, v1 (18, no robust) was 54% 2-voxel members.
# vf counts the 5.9% forced solid. v1 0.08 gave SF 2.16, robust costs stiffness so 0.09
min_thickness_mm = 24.0
robust_eta = [0.75, 0.5, 0.25]
penalty_schedule = [1.0, 2.0, 3.0]
beta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
max_iters_per_stage = 35
normalize_loads = true
move_limit = 0.1
tol = 0.01
symmetry = ["y"]
feasible_start = true
reinforce_max_rounds = 0

[export]
stl_path = "../ACINONYX/out/parts/heph_v2/hip_module.stl"
max_volume_drift_pct = 2.0
upsample = 2
smooth_iters = 16
"""
    out = Path(__file__).with_name("hip_module.toml")
    out.write_text(toml, encoding="utf-8")
    print(f"-> {out}")
    for name, (ring, flange, mom) in [("fore", fore), ("hind", hind), ("side_out", side_out), ("side_in", side_in)]:
        print(f"  {name:9s} ring {fmt(ring)}  flange {fmt(flange)}  Mx {mom[0]:.1f}")


if __name__ == "__main__":
    main()
