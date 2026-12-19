#props.py  Mass props of a generated STL, straight from the triangles
# volume, mass, COM and inertia about the joint axis (z through a point in the spec frame). prints a toml-ish blob.
# usage: python props.py part.stl rho_kg_m3 axis_x_mm axis_y_mm     (run it with HEPHAESTUS's venv, needs its stl reader)
import sys
import numpy as np
from hephaestus.core.stl import read_binary_stl

stl, rho, ax, ay = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
verts, faces = read_binary_stl(stl)
a, b, c = (verts[faces[:, i]].astype(float) for i in range(3))
v6 = np.einsum("ij,ij->i", a, np.cross(b, c))        # 6 x signed tet volume against the origin
vol = v6.sum() / 6.0                                  # mm^3
if vol <= 0:
    raise SystemExit(f"{stl}: volume {vol} mm^3, mesh is inside out or broken")
com = ((a + b + c) / 4.0 * v6[:, None]).sum(0) / 6.0 / vol

# second moments about the joint axis: shift so the axis is the z axis, then int x^2 + y^2 over every tet
o = np.array([ax, ay, 0.0])
a, b, c = a - o, b - o, c - o
sq = lambda i: a[:, i]**2 + b[:, i]**2 + c[:, i]**2 + a[:, i]*b[:, i] + a[:, i]*c[:, i] + b[:, i]*c[:, i]
i_axis_mm5 = ((sq(0) + sq(1)) * v6).sum() / 60.0
mass = vol * 1e-9 * rho
print(f"volume_cm3 = {vol / 1000:.2f}")
print(f"mass_kg = {mass:.4f}")
print(f"com_mm = [{com[0]:.1f}, {com[1]:.1f}, {com[2]:.1f}]")
print(f"i_joint_kgm2 = {i_axis_mm5 * 1e-15 * rho:.6f}")
