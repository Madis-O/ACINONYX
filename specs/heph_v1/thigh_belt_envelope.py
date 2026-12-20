#thigh_belt_envelope.py  Builds the keep-out the knee belt sweeps through inside the thigh slot
# hull of the r 35 hip pulley and the r 49.7 knee pulley (35 x 1.42) + belt + clearance, so the cheeks stay clear of the 1.42x pulley.
# run with HEPHAESTUS's venv: python specs/heph_v1/thigh_belt_envelope.py  ->  out/parts/heph_v1/thigh_belt_envelope.stl (keep_out in heph_v1/thigh.toml)

from pathlib import Path

import numpy as np
from skimage import measure

from hephaestus.core.stl import write_binary_stl

# thigh spec frame (mm): hip axis x 45, knee axis x 495, both at y 57. slot between the cheeks is z 12..36
HIP, KNEE, Y0 = 45.0, 495.0, 57.0
R_HIP = 40.0     # r 35 pulley + 5, same as the old hip_pulley keep-out
R_KNEE = 55.0    # r 49.7 pulley + ~3.5 belt + 2 clearance
Z0, Z1 = 12.0, 36.0
H = 1.0          # sample pitch, hephaestus re-voxelizes it anyway


def main():
    xs = np.arange(HIP - R_HIP - 2, KNEE + R_KNEE + 2, H) + 0.5 * H
    ys = np.arange(Y0 - R_KNEE - 2, Y0 + R_KNEE + 2, H) + 0.5 * H
    zs = np.arange(Z0, Z1, H) + 0.5 * H
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    # hull of 2 discs = union of discs sliding from one to the other with the radius going linear
    inside = np.zeros(X.shape, dtype=bool)
    for t in np.linspace(0.0, 1.0, 451):
        cx, r = HIP + t * (KNEE - HIP), R_HIP + t * (R_KNEE - R_HIP)
        inside |= np.hypot(X - cx, Y - Y0) <= r
    vol = np.repeat(inside[:, :, None], len(zs), axis=2)

    padded = np.pad(vol.astype(np.float32), 1)
    verts, faces, _, _ = measure.marching_cubes(padded, 0.5, spacing=(H, H, H))
    verts += np.array([xs[0], ys[0], zs[0]]) - H  # pad shift back into the spec frame
    out = Path(__file__).resolve().parents[2] / "out" / "parts" / "heph_v1" / "thigh_belt_envelope.stl"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_binary_stl(out, verts, faces[:, ::-1])  # MC on a 0/1 field winds inward, flip it
    print(f"belt envelope -> {out}  {len(faces)} tris, {vol.sum() * H**3 / 1000:.1f} cm3, y {Y0 - R_KNEE:.0f}..{Y0 + R_KNEE:.0f} at the knee")


if __name__ == "__main__":
    main()
