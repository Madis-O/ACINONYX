#render_assembly.py  Renders out/parts/heph_vN/assembly.stl from one angle, parts coloured by kind
# usage: render_assembly.py elev azim out.png [heph_v3]   (run 3 at once for 3 angles, matplotlib is slow on 1.5M tris)
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from hephaestus.core.stl import read_binary_stl

P = Path(__file__).resolve().parent.parent / "out" / "parts" / (sys.argv[4] if len(sys.argv) > 4 else "heph_v3")
elev, azim, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
v, f = read_binary_stl(P / "assembly.stl")[:2]
kinds = np.load(P / "assembly_kinds.npy")
BASE = {"body": (0.62, 0.64, 0.68), "abad": (0.80, 0.82, 0.85), "thigh": (0.80, 0.82, 0.85),
        "shank": (0.80, 0.82, 0.85), "act": (0.16, 0.16, 0.18)}
base = np.array([BASE[k] for k in kinds])
base[kinds == "act"] *= 1.0

tri = v[f]
fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
vn = np.zeros_like(v)
for k in range(3):
    np.add.at(vn, f[:, k], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
n = vn[f].mean(1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12

e, a = np.radians(elev), np.radians(azim)
cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
up = np.array([0, 0, 1.0]) - cam * cam[2]; up /= np.linalg.norm(up)
right = np.cross(cam, up)
key = cam + 0.9 * up - 0.7 * right; key /= np.linalg.norm(key)
fill = cam - 0.5 * up + 0.8 * right; fill /= np.linalg.norm(fill)
d = 0.75 * np.clip(n @ key, 0, None) + 0.25 * np.clip(n @ fill, 0, None)
h = (key + cam) / np.linalg.norm(key + cam)
spec = np.clip(n @ h, 0, None) ** 30
rim = np.clip(1 - np.abs(n @ cam), 0, 1) ** 3
col = base * np.clip(0.2 + 0.85 * d, 0, 1)[:, None] + 0.3 * spec[:, None] + np.array([1.0, 0.55, 0.15]) * 0.10 * rim[:, None]
col = np.column_stack([np.clip(col, 0, 1), np.ones(len(col))])

fig = plt.figure(figsize=(16, 12), facecolor="#1f2023")
ax = fig.add_axes([0, 0, 1, 1], projection="3d", proj_type="ortho", facecolor="#1f2023")
ax.view_init(elev=elev, azim=azim)
ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolors=col, linewidths=0.1))
lo, hi = v.min(0), v.max(0); mid, r = (lo + hi) / 2, (hi - lo).max() / 2
ax.set_xlim(mid[0] - r, mid[0] + r); ax.set_ylim(mid[1] - r, mid[1] + r); ax.set_zlim(mid[2] - r, mid[2] + r)
ax.set_box_aspect((1, 1, 1), zoom=1.3); ax.set_axis_off()
fig.savefig(out, facecolor="#1f2023", dpi=100)
print("saved", out)
