#acx_flange_arch.py  Builds the little arch STL inside the thigh's hip flange ring
# printed standing on the hip end, the top of the r 30 hole is a flat roof nobody holds up. this fills it to a 45 deg teardrop so it prints.
# run with HEPHAESTUS's venv: python specs/acx_flange_arch.py  ->  out/parts/acx_flange_arch.stl   (keep_in in the Ti thigh specs)
# 3 mm specs sit on another raster: python specs/acx_flange_arch.py 45 57 29 acx_flange_arch_3mm

import sys
from pathlib import Path

import numpy as np
from skimage import measure

from hephaestus.core.stl import write_binary_stl

# thigh spec frame (mm): hip axis at x 44, y 56. flange slab is z 43..48 on the actuator side
HIP = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (44.0, 56.0)
CUT = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0   # where the 45 deg lines start. 29 keeps 3 mm voxel centres off the line
NAME = sys.argv[4] if len(sys.argv) > 4 else "acx_flange_arch"
R_IN = 30.0           # flange ring inner radius, same as the spec
Z0, Z1 = 43.0, 48.0
H = 1.0               # sample pitch, hephaestus re-voxelizes it anyway


def main():
    xs = np.arange(HIP[0] - 2, HIP[0] + R_IN + 4, H) + 0.5 * H
    ys = np.arange(HIP[1] - R_IN - 4, HIP[1] + R_IN + 4, H) + 0.5 * H
    zs = np.arange(Z0, Z1, H) + 0.5 * H
    X, Y, _ = np.meshgrid(xs, ys, zs, indexing="ij")
    dx, dy = X - HIP[0], np.abs(Y - HIP[1])
    # above the two 45 deg lines that start where the ring is widest, and a hair into the ring so they fuse
    vol = (dx + dy >= CUT) & (np.hypot(dx, dy) < R_IN + 1.0)

    padded = np.pad(vol.astype(np.float32), 1)
    verts, faces, _, _ = measure.marching_cubes(padded, 0.5, spacing=(H, H, H))
    verts += np.array([xs[0], ys[0], zs[0]]) - H  # pad shift back into the spec frame
    out = Path(__file__).resolve().parents[1] / "out" / "parts" / f"{NAME}.stl"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_binary_stl(out, verts, faces[:, ::-1])  # MC on a 0/1 field winds inward, flip it
    print(f"flange arch -> {out}  {len(faces)} tris, {vol.sum() * H**3 / 1000:.1f} cm3")


if __name__ == "__main__":
    main()
