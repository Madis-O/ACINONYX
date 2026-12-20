#frame.py  Writes heph_v3/frame.toml, the one-piece printed body frame (all 4 ab/ad actuators + battery bay)
# same box, mounts, bays and loads as the frame question, loads per actuator from the hip_module math. rerun after changing a number.
# run: python specs/heph_v3/frame.py  ->  specs/heph_v3/frame.toml

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "heph_v1"))  # load math lives in heph_v1/hip_module.py
from hip_module import FORE, HIND, SIDE, actuator_loads, mirror, fmt  # noqa: E402

# frame (mm): x 0 = rear end face, 800 = nose. y 0..240, left = +y, centre 120. z 0 = floor, 120 = lid
L, W, H = 800.0, 240.0, 120.0
VOX = 4.0
Y = {"L": 180.0, "R": 60.0}
Z = 60.0
# hip_module coords (x 0 inboard, 96 end face). front module sits at x 704..800 as is,
# rear module is the same block turned 180 about z: x -> 96 - x, y -> 240 - y
HM = {"ring": 91.5, "flange": 12.0, "act": 57.0, "bore": 9.0}


def front_x(xm):
    return 704.0 + xm


def rear_x(xm):
    return 96.0 - xm


def rear_turn(ring, flange, mom):
    """hip_module L-actuator loads -> frame coords for the rear block (180 about z flips x and y)"""
    f = lambda v: (-v[0], -v[1], v[2])
    return f(ring), f(flange), f(mom)


def leg(corner, kind, side_push=0.0):
    """ring/flange/moment for one leg corner in frame coords. kind = 'fore' or 'hind' peak ground force.
    side_push = sideways foot force as a fraction of vertical, + = toward frame +y"""
    fx, fz = FORE if kind == "fore" else HIND
    fy = side_push * fz
    end, side = corner
    if end == "F":
        return actuator_loads(fx, fz, fy) if side == "L" else mirror(*actuator_loads(fx, fz, -fy))
    # rear block is turned 180: world +x / +y are module -x / -y. module L sits on frame R
    if side == "R":
        return rear_turn(*actuator_loads(-fx, fz, -fy))
    return rear_turn(*mirror(*actuator_loads(-fx, fz, fy)))


def rows(group, corner, ring, flange, mom, why):
    end, side = corner
    xr = front_x(HM["ring"]) if end == "F" else rear_x(HM["ring"])
    xf = front_x(HM["flange"]) if end == "F" else rear_x(HM["flange"])
    return f"""
# {why}
[[loads]]
name = "{group}_{corner}_ring"
group = "{group}"
region = "bore"
center_mm = [{xr}, {Y[side]}, {Z}]
axis = "x"
radius_mm = 46.5
spans_mm = [[{xr - 4.5}, {xr + 4.5}]]
force_n = {fmt(ring)}

[[loads]]
name = "{group}_{corner}_flange"
group = "{group}"
region = "bore"
center_mm = [{xf}, {Y[side]}, {Z}]
axis = "x"
radius_mm = 30.0
spans_mm = [[{xf - 6.0}, {xf + 6.0}]]
force_n = {fmt(flange)}
moment_nm = {fmt(mom)}
"""


def kick_rows(corner, sign):
    end, side = corner
    xf = front_x(HM["flange"]) if end == "F" else rear_x(HM["flange"])
    return f"""
[[loads]]
name = "abad_kick_{corner}"
group = "abad_kick"
region = "bore"
center_mm = [{xf}, {Y[side]}, {Z}]
axis = "x"
radius_mm = 30.0
spans_mm = [[{xf - 6.0}, {xf + 6.0}]]
force_n = [0.0, {sign * 700.0:.1f}, 160.0]
moment_nm = [{sign * 286.2:.1f}, 0.0, 0.0]
"""


def mount_regions(corner):
    end, side = corner
    fx = front_x if end == "F" else rear_x
    y = Y[side]
    return f"""
[[keep_out]]
name = "actuator_{corner}"
shape = "cylinder"
center_mm = [{fx(HM['act'])}, {y}, {Z}]
axis = "x"
radius_mm = 46.5
length_mm = 78.0

[[keep_out]]
name = "cable_bore_{corner}"
shape = "cylinder"
center_mm = [{fx(HM['bore'])}, {y}, {Z}]
axis = "x"
radius_mm = 30.0
length_mm = 18.0

[[keep_in]]
name = "flange_{corner}"
shape = "cylinder"
center_mm = [{fx(HM['flange'])}, {y}, {Z}]
axis = "x"
radius_mm = 42.0
inner_radius_mm = 30.1
# 11 not 12: at 4 mm a voxel centre sits right on the flange / actuator face and lands in both
length_mm = 11.0

[[keep_in]]
name = "support_ring_{corner}"
shape = "cylinder"
center_mm = [{fx(HM['ring'])}, {y}, {Z}]
axis = "x"
radius_mm = 54.0
inner_radius_mm = 46.6
length_mm = 9.0
"""


def main():
    loads = "".join([
        rows("diagonal_A", "FL", *leg("FL", "fore"), "diagonal_A: FL + RR at peak ground force, the trot stance that twists the body"),
        rows("diagonal_A", "RR", *leg("RR", "hind"), "diagonal_A, rear leg"),
        rows("diagonal_B", "FR", *leg("FR", "fore"), "diagonal_B: FR + RL, other half of the stride"),
        rows("diagonal_B", "RL", *leg("RL", "hind"), "diagonal_B, rear leg"),
        rows("bound_front", "FL", *leg("FL", "fore"), "bound / gallop landing: both front legs together"),
        rows("bound_front", "FR", *leg("FR", "fore"), "bound, other side"),
        rows("bound_rear", "RL", *leg("RL", "hind"), "bound push-off: both rear legs"),
        rows("bound_rear", "RR", *leg("RR", "hind"), "bound push-off, other side"),
        rows("lateral", "FL", *leg("FL", "fore", SIDE), f"lateral: diagonal_A + {SIDE} x vertical sideways, both feet pushed toward +y [M]"),
        rows("lateral", "RR", *leg("RR", "hind", SIDE), "lateral, rear leg (its foot is on -y, so +y = inboard)"),
        "\n# abad_kick: legs in the air, FL and RR swing their 4.9 kg leg around the ab/ad axis at peak torque [M]",
        kick_rows("FL", 1.0),
        kick_rows("RR", -1.0),
    ])
    mounts = "".join(mount_regions(c) for c in ("FL", "FR", "RL", "RR"))

    # bays: pack 300 x 76 x 32 + electronics 120 x 80 x 40 on top of it. both open to the lid,
    # so the pack drops in from the top and the lid is the only thing to unbolt
    bay_x0, bay_x1 = 244.0, 556.0
    # 76..164 not 78..162: 78 is a voxel centre at 4 mm, rim and bay both grabbed it
    bay_y0, bay_y1 = 76.0, 164.0
    toml = f"""# heph_v3 frame  Acinonyx one-piece body frame, printed Scalmalloy, loads x2.5, target SF >= 1 on these
# GENERATED by frame.py, edit that and rerun. same box / mounts / bays as the frame question, hip_module load math.
# x 0 = rear end face, 800 = nose. y left = +y, centre 120. z 0 = floor, 120 = lid. actuators 92 OD x 75 along x at y 60/180, z 60.
# battery + electronics bay is open straight up to the lid: pack drops in from the top. lid rim + tray floor forced solid.
# robust projection (eroded / blueprint / dilated) so members can't go under ~2 x filter radius = no 1-voxel strings.

[meta]
name = "acx-frame-v3"

[design_space]
length_mm = {L}
height_mm = {W}
width_mm = {H}
voxel_mm = {VOX}

# 3D Systems Scalmalloy sheet: yield 490, 2.67 g/cc. E 70 GPa from memory [M]
[material]
name = "Scalmalloy"
E_mpa = 70000.0
nu = 0.33
yield_mpa = 490.0

# body is free in real life: hold it under the pack where most of the mass sits, legs push against that
[boundary]
fixed_face = "z_min"
box_min_mm = [{bay_x0 + 6}, {bay_y0 + 4}, 0.0]
box_max_mm = [{bay_x1 - 6}, {bay_y1 - 4}, 0.0]
{loads}{mounts}
# pack 300 x 76 x 32 + electronics 120 x 80 x 40 stacked, air around it, open up to the lid
[[keep_out]]
name = "bay"
shape = "box"
min_mm = [{bay_x0}, {bay_y0}, 4.0]
max_mm = [{bay_x1}, {bay_y1}, {H}]

# tray floor under the pack, one voxel
[[keep_in]]
name = "tray"
shape = "box"
min_mm = [{bay_x0}, {bay_y0}, 0.0]
max_mm = [{bay_x1}, {bay_y1}, 4.0]

# lid rim: 12 wide, 8 deep frame around the bay opening for the lid bolts
[[keep_in]]
name = "lid_rim_left"
shape = "box"
min_mm = [{bay_x0 - 12}, {bay_y1}, {H - 8}]
max_mm = [{bay_x1 + 12}, {bay_y1 + 12}, {H}]

[[keep_in]]
name = "lid_rim_right"
shape = "box"
min_mm = [{bay_x0 - 12}, {bay_y0 - 12}, {H - 8}]
max_mm = [{bay_x1 + 12}, {bay_y0}, {H}]

[[keep_in]]
name = "lid_rim_rear"
shape = "box"
min_mm = [{bay_x0 - 12}, {bay_y0}, {H - 8}]
max_mm = [{bay_x0}, {bay_y1}, {H}]

[[keep_in]]
name = "lid_rim_front"
shape = "box"
min_mm = [{bay_x1}, {bay_y0}, {H - 8}]
max_mm = [{bay_x1 + 12}, {bay_y1}, {H}]

[optimize]
optimizer = "mma"
objective = "min_compliance"
# 0.07 of the 23 L box ~ 4.3 kg, budget says 5.54
volume_fraction = 0.07
# filter radius 16 = 4 voxels. with robust_eta the eroded design has to carry the load too, so members stay fat
min_thickness_mm = 32.0
robust_eta = [0.75, 0.5, 0.25]
penalty_schedule = [1.0, 2.0, 3.0]
beta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
max_iters_per_stage = 30
normalize_loads = true
move_limit = 0.1
tol = 0.01
# left = right, front = rear: same block both ends
symmetry = ["x", "y"]
feasible_start = true
reinforce_max_rounds = 0

[export]
stl_path = "../ACINONYX/out/parts/heph_v3/frame.stl"
max_volume_drift_pct = 2.0
upsample = 2
smooth_iters = 16
"""
    out = Path(__file__).with_name("frame.toml")
    out.write_text(toml, encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
