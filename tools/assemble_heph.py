#assemble_heph.py  Puts the heph_vN printed parts together into one robot, standing pose, feet under the hips
# body frame + 4 ab/ad links + 4 thighs + 4 shanks + the actuators as dumb cylinders. writes one STL + a render.
# run from HEPHAESTUS (needs its venv): .venv/Scripts/python ../ACINONYX/tools/assemble_heph.py [heph_v3]

import sys
from pathlib import Path

import numpy as np

from hephaestus.core.stl import read_binary_stl, write_binary_stl

ROOT = Path(__file__).resolve().parent.parent
PARTS = ROOT / "out" / "parts" / (sys.argv[1] if len(sys.argv) > 1 else "heph_v3")

# body frame (mm): X forward (rear face 0, nose 800), Y left (centre 120), Z up (floor 0). ab/ad axes at Y 60/180, Z 60
BODY_L, BODY_C, AXIS_Z = 800.0, 120.0, 60.0
THIGH, SHANK, FOOT_DROP = 450.0, 300.0, 565.0   # hip->knee, knee->foot, foot under the hip axis


def part(name):
    """newest STL for a part: the 1.5 mm rerun if it landed, else the 3 mm one"""
    for stem in (name, f"{name}_3mm"):
        p = PARTS / f"{stem}.stl"
        if p.exists():
            v, f = read_binary_stl(p)[:2]
            return v.astype(np.float64), f, stem
    raise SystemExit(f"no STL for {name} in {PARTS}")


def place(v, f, rot, shift):
    """rotate (3x3 maps local -> body) then shift. a mirror flips the winding so the STL stays outward"""
    out = v @ rot.T + shift
    return out, (f[:, ::-1] if np.linalg.det(rot) < 0 else f)


def cylinder(c, axis, r, length, n=48):
    """closed cylinder mesh along body axis 0/1/2, for the actuators"""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.zeros((n, 3))
    a, b = [i for i in range(3) if i != axis]
    ring[:, a], ring[:, b] = r * np.cos(t), r * np.sin(t)
    lo, hi = ring.copy(), ring.copy()
    lo[:, axis], hi[:, axis] = -length / 2, length / 2
    v = np.vstack([lo, hi, [[0, 0, 0]], [[0, 0, 0]]]) + np.asarray(c, float)
    v[2 * n, axis] += -length / 2
    v[2 * n + 1, axis] += length / 2
    i = np.arange(n); j = (i + 1) % n
    f = np.vstack([np.c_[i, j, n + j], np.c_[i, n + j, n + i],
                   np.c_[np.full(n, 2 * n), j, i], np.c_[np.full(n, 2 * n + 1), n + i, n + j]])
    return v, f


def leg(end, side):
    """ab/ad link + thigh + shank + 3 actuators for one corner, as (verts, faces, kind) chunks"""
    sx = 1.0 if end == "F" else -1.0            # rear legs point the other way along X
    sy = 1.0 if side == "L" else -1.0           # right legs are the mirror
    face_x = BODY_L if end == "F" else 0.0
    ab_y = BODY_C + sy * 60.0
    out = []

    # ab/ad link: x along X away from the body, y outboard, z up. ab/ad axis at (y 42, z 54), hip axis at x 62
    v, f, _ = part("abad_link")
    rot = np.diag([sx, sy, 1.0])
    out.append((*place(v, f, rot, np.array([face_x, ab_y, AXIS_Z]) - rot @ [0.0, 42.0, 54.0]), "abad"))

    hip = np.array([face_x + sx * 62.0, 0.0, AXIS_Z])
    hip_out_y = ab_y + sy * 150.0                # actuator stack ends at link y 192, 150 out from the ab/ad axis

    # knee: foot right under the hip. front knee (elbow) points back, rear knee points forward like a cat
    c = (THIGH**2 + FOOT_DROP**2 - SHANK**2) / (2 * THIGH * FOOT_DROP)
    a = np.arccos(c) * (-1.0 if end == "F" else 1.0)
    d = np.array([np.sin(a), 0.0, -np.cos(a)])   # hip -> knee
    knee = hip + THIGH * d
    foot = hip + np.array([0.0, 0.0, -FOOT_DROP])
    ds = (foot - knee) / np.linalg.norm(foot - knee)

    def limb(name, axis_xy, along, z_to_y0, kind):
        # local x along the limb, local y fore-aft in the leg plane, local z = joint axis -> body Y
        v, f, _ = part(name)
        perp = np.array([along[2], 0.0, -along[0]]) * -1.0
        rot = np.column_stack([along, perp, [0.0, -sy, 0.0]])
        origin = (hip if kind == "thigh" else knee).copy()
        origin[1] = z_to_y0
        out.append((*place(v, f, rot, origin - rot @ [axis_xy[0], axis_xy[1], 0.0]), kind))

    # thigh z 48 face bolts on the hip output, so local z 0 sits 48 further out
    limb("thigh", (45.0, 57.0), d, hip_out_y + sy * 48.0, "thigh")
    # shank z 0..24 rides in the thigh slot z 12..36
    limb("shank", (20.0, 24.0), ds, hip_out_y + sy * 36.0, "shank")

    # actuators: ab/ad in the body, knee + hip stacked on the hip axis in the link
    out.append((*cylinder([face_x - sx * 39.0, ab_y, AXIS_Z], 0, 46.0, 75.0), "act"))
    out.append((*cylinder([hip[0], ab_y + sy * 79.5, AXIS_Z], 1, 46.0, 75.0), "act"))
    out.append((*cylinder([hip[0], ab_y + sy * 154.5, AXIS_Z], 1, 46.0, 75.0), "act"))
    return out


def body():
    p = PARTS / "frame.stl"
    if p.exists():
        v, f = read_binary_stl(p)[:2]
        return [(v.astype(np.float64), f, "body")], "frame"
    # no frame yet: the 2 hip modules, rear one turned 180 about z
    v, f, _ = part("hip_module")
    front = place(v, f, np.eye(3), np.array([BODY_L - 96.0, 0.0, 0.0]))
    rear = place(v, f, np.diag([-1.0, -1.0, 1.0]), np.array([96.0, 240.0, 0.0]))
    return [(*front, "body"), (*rear, "body")], "2 hip modules"


def main():
    chunks, body_name = body()
    for end in "FR":
        for side in "LR":
            chunks += leg(end, side)
    # drop it so the feet stand on z 0
    zmin = AXIS_Z - FOOT_DROP
    verts, faces, kinds, n0 = [], [], [], 0
    for v, f, k in chunks:
        verts.append(v - [0, 0, zmin]); faces.append(f + n0); kinds += [k] * len(f); n0 += len(v)
    v, f = np.vstack(verts), np.vstack(faces)
    out = PARTS / "assembly.stl"
    write_binary_stl(out, v, f)
    np.save(PARTS / "assembly_kinds.npy", np.array(kinds))
    print(f"-> {out}  ({len(f)} tris, body = {body_name}, legs = "
          f"{part('abad_link')[2]} / {part('thigh')[2]} / {part('shank')[2]})")


if __name__ == "__main__":
    sys.exit(main())
