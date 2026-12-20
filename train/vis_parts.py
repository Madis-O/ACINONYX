#vis_parts.py  The real Hephaestus parts as see-only meshes for play_mj's videos
# Takes the heph_v4 STLs (spec frame, mm), moves each into its MuJoCo body frame at zero joint angles (m), writes them to out/vis. physics never sees them.
# placement is the same math as tools/assemble_heph.py, just per body instead of one standing pose. usage: python vis_parts.py  (any python with numpy)
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "out", "parts", "heph_v4")
OUT = os.path.join(HERE, "out", "vis")
STL = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def read(name):
    p = os.path.join(SRC, f"{name}.stl")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}, assemble heph_v4 first")
    with open(p, "rb") as f:
        f.read(80)
        n = int(np.frombuffer(f.read(4), "<u4")[0])
        return np.frombuffer(f.read(n * STL.itemsize), STL)["v"].astype(np.float64)   # (n, 3, 3) mm


def thin(tris, cap=190_000):
    """mujoco won't load an STL over 200k faces. snap vertices to a grid and drop the triangles that collapse,
    grid grows until it fits. see-only, a mm or two of detail is fine"""
    cell = 0.0005
    while len(tris) > cap:
        q = np.round(tris / cell)
        ok = ~((q[:, 0] == q[:, 1]).all(1) | (q[:, 1] == q[:, 2]).all(1) | (q[:, 0] == q[:, 2]).all(1))
        tris = (q[ok] * cell)
        cell *= 1.5
    return tris


def write(name, tris):
    tris = thin(tris)
    os.makedirs(OUT, exist_ok=True)
    rec = np.zeros(len(tris), STL)
    rec["v"] = tris
    with open(os.path.join(OUT, f"{name}.stl"), "wb") as f:
        f.write(b"vis_parts".ljust(80, b" "))
        f.write(np.uint32(len(tris)).tobytes())
        f.write(rec.tobytes())


def move(tris, rot, origin_mm):
    """spec frame mm -> body frame m. a mirror flips winding so the faces still point out"""
    t = (tris - origin_mm) @ np.asarray(rot, float).T / 1000.0
    return t[:, ::-1] if np.linalg.det(rot) < 0 else t


def main():
    # frame: centre of the 800 x 240 x 120 box sits on the torso body origin
    write("frame", move(read("frame"), np.eye(3), [400.0, 120.0, 60.0]))
    link, thigh, shank = read("abad_link"), read("thigh"), read("shank")
    for sx, end in ((1, "F"), (-1, "R")):
        for sy, side in ((1, "L"), (-1, "R")):
            # ab/ad link: module body origin is the hip axis on the ab/ad axis = link (62, 42, 54)
            write(f"abad_{end}{side}", move(link, np.diag([sx, sy, 1.0]), [62.0, 42.0, 54.0]))
    for sy, side in ((1, "L"), (-1, "R")):
        # limbs hang straight down at q = 0: local x (along) -> -z, local y (fore-aft) -> +x, local z (joint axis) -> -sy y
        rot = np.array([[0, 1, 0], [0, 0, -sy], [-1, 0, 0]], float)
        write(f"thigh_{side}", move(thigh, rot, [45.0, 57.0, 24.0]))   # hip axis, mid width
        write(f"shank_{side}", move(shank, rot, [20.0, 24.0, 12.0]))   # knee axis, mid width
    print(f"-> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
