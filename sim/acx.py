#acx.py  Builds Acinonyx's MuJoCo model (MJCF) from acinonyx.toml
# Same builder style as Mac's mac.py: ab/ad + hip + knee per leg (BP2 has ab/ad), hip + knee motors on the ab/ad module, short shank, slide spring, toe. hinge axis -y so + swings the foot forward, same sign as model/sagittal.py. drive() = PD through sim/motor.py. python sim/acx.py runs a stand check.
# run with the Isaac env like Mac: uv run --project ../../IsaacLab --extra importers python sim/acx.py  (from ACINONYX/)
import math
import os
import sys
import tomllib
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import motor  # noqa: E402

C = tomllib.loads((HERE.parent / "acinonyx.toml").read_text())
BODY, LEG, BUS, CON, SIM = C["body"], C["leg"], C["bus"], C["contact"], C["sim"]
ACT = motor.derive(C["actuator"])
KNEE = motor.knee(ACT)   # belt after the gearbox, 12 x 1.42
LEGS = [("FL", 1, 1), ("FR", 1, -1), ("RL", -1, 1), ("RR", -1, -1)]   # name, x sign, y sign
JOINTS = [f"{n}_{j}" for n, _, _ in LEGS for j in ("hip", "knee")]   # the sagittal ones, trot ref drives these
ABAD = [f"{n}_ab" for n, _, _ in LEGS]
UPPER = LEG["thigh_m"]
LOWER = LEG["shank_m"] + LEG["spring_rest_m"] + LEG["toe_m"]   # knee -> foot at spring rest
EXT = 0.78                 # standing height / full leg, same as Mac. 0.78 * 0.70 = 0.546, right at hip_h 0.55
KP, KD = SIM["kp"], SIM["kd"]
AB_RANGE = float(os.environ.get("ACX_AB_RANGE", 0.5))   # rad. real ab/ad stops at +-0.5, bigger is a sim what-if for the get-up test


def leg_mass():
    return LEG["thigh_mass_kg"] + LEG["shank_mass_kg"] + LEG["toe_mass_kg"]


def module_mass():
    """hip + knee actuator ride on the ab/ad link, right at the hip (knee by belt), not on the thigh"""
    return 2 * ACT["mass_kg"] + C["budget"]["abad_link_kg"]


def torso_mass():
    m = BODY["mass_kg"] - 4 * (leg_mass() + module_mass())   # torso keeps the 4 ab/ad actuators + battery + frame
    if m <= 0:
        raise SystemExit(f"legs + hip modules weigh more than the whole robot ({4 * (leg_mass() + module_mass()):.1f} kg vs {BODY['mass_kg']} kg)")
    return m


def stand_angles(ext=EXT):
    """hip + knee that put the foot straight under the hip at ext * full leg. unequal links, so law of cosines"""
    h = ext * (UPPER + LOWER)
    k = math.acos((h * h - UPPER**2 - LOWER**2) / (2 * UPPER * LOWER))
    knee = -k   # knee behind, like Mac / colloc
    hip = -math.atan2(LOWER * math.sin(knee), UPPER + LOWER * math.cos(knee))
    return hip, knee


def mjcf(ext=EXT, drop=0.0):
    arm = motor.armature(ACT)   # fails loud if the rotor inertia isn't in the toml
    arm_k = motor.armature(KNEE)
    z0 = ext * (UPPER + LOWER) + CON["foot_r_m"] + drop
    sl_lo, sl_hi = -0.05, 0.10   # same slide window as colloc, the spring sets where it sits
    legs, acts, excl = "", "", ""
    for n, sx, sy in LEGS:
        legs += f"""
      <body name="{n}_module" pos="{sx * BODY['hip_x_m']} {sy * BODY['hip_y_m']} 0">
       <joint name="{n}_ab" type="hinge" axis="1 0 0" range="{-AB_RANGE} {AB_RANGE}" armature="{arm}" damping="0.05"/>
       <geom type="cylinder" fromto="0 0 0 0 {sy * LEG['abad_offset_m']} 0" size="0.06" mass="{module_mass()}" rgba="0.3 0.3 0.35 1"/>
      <body name="{n}_thigh" pos="0 {sy * LEG['abad_offset_m']} 0">
        <joint name="{n}_hip" type="hinge" axis="0 -1 0" range="-1.8 1.8" armature="{arm}" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-UPPER}" size="0.03" mass="{LEG['thigh_mass_kg']}"/>
        <body name="{n}_shank" pos="0 0 {-UPPER}">
          <joint name="{n}_knee" type="hinge" axis="0 -1 0" range="-2.6 -0.05" armature="{arm_k}" damping="0.05"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-LEG['shank_m']}" size="0.015" mass="{LEG['shank_mass_kg']}"/>
          <body name="{n}_toe" pos="0 0 {-(LEG['shank_m'] + LEG['spring_rest_m'])}">
            <joint name="{n}_spring" type="slide" axis="0 0 1" range="{sl_lo} {sl_hi}" stiffness="{LEG['spring_k_nm']}" damping="{LEG['spring_c_nsm']}"/>
            <geom type="capsule" fromto="0 0 {LEG['spring_rest_m']} 0 0 0" size="0.008" mass="0.0001" contype="0" conaffinity="0" rgba="0.8 0.3 0.3 1"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-LEG['toe_m']}" size="0.012" mass="{LEG['toe_mass_kg']}"/>
            <geom name="{n}_foot" type="sphere" pos="0 0 {-LEG['toe_m']}" size="{CON['foot_r_m']}" mass="0.0001" friction="{CON['mu']} 0.005 0.0001"/>
          </body>
        </body>
      </body>
      </body>"""
        excl += f'    <exclude body1="body" body2="{n}_thigh"/>\n'   # thigh is a grandchild now, top of it sits inside the torso box
        for j in ("ab", "hip", "knee"):
            acts += f'    <motor name="{n}_{j}" joint="{n}_{j}"/>\n'
    return f"""<mujoco model="acinonyx">
  <compiler angle="radian"/>
  <option timestep="{SIM['physics_dt']}" integrator="implicitfast"/>
  <visual><global offwidth="960" offheight="540"/></visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="200 5 0.1" friction="{CON['mu']}"/>
    <body name="body" pos="0 0 {z0}">
      <freejoint name="root"/>
      <geom type="box" size="{BODY['length_m'] / 2} {BODY['width_m'] / 2} {BODY['height_m'] / 2}" mass="{torso_mass()}" rgba="0.7 0.7 0.75 1"/>{legs}
    </body>
  </worldbody>
  <contact>
{excl}  </contact>
  <actuator>
{acts}  </actuator>
</mujoco>"""


def load(ext=EXT, drop=0.0):
    m = mujoco.MjModel.from_xml_string(mjcf(ext, drop))
    d = mujoco.MjData(m)
    hip, knee = stand_angles(ext)
    for n, _, _ in LEGS:
        d.qpos[m.joint(f"{n}_hip").qposadr] = hip
        d.qpos[m.joint(f"{n}_knee").qposadr] = knee
    mujoco.mj_forward(m, d)
    return m, d


def targets(m, ext=EXT):
    hip, knee = stand_angles(ext)
    t = np.zeros(m.nu)
    for n, _, _ in LEGS:
        t[m.actuator(f"{n}_hip").id] = hip
        t[m.actuator(f"{n}_knee").id] = knee
    return t


_cache = {}


def drive(m, d, q_des, v_bus):
    """PD on every joint, then motor.step: back-EMF clip at the live bus voltage, pack sag, regen clamp. returns new v_bus"""
    if id(m) not in _cache:
        jid = m.actuator_trnid[:, 0]
        kn = np.array([m.actuator(i).name.endswith("_knee") for i in range(m.nu)])
        a = dict(ACT, tau_peak=np.where(kn, KNEE["tau_peak"], ACT["tau_peak"]), w_noload=np.where(kn, KNEE["w_noload"], ACT["w_noload"]))
        _cache[id(m)] = (m.jnt_qposadr[jid], m.jnt_dofadr[jid], a)
    qa, da, a = _cache[id(m)]
    q, w = d.qpos[qa], d.qvel[da]
    tau, v_bus, _ = motor.step(KP * (np.asarray(q_des) - q) - KD * w, w, a, BUS, v_bus)
    d.ctrl[:] = tau
    return v_bus


def stand_check(seconds=3.0):
    """drop 2 cm onto the floor, hold the stand pose. hip height has to settle near target, no joint at its limit"""
    m, d = load(drop=0.02)
    tgt, v = targets(m), BUS["v_oc"]
    body = m.body("body").id
    h_goal = EXT * (UPPER + LOWER)
    print(f"total mass {m.body_mass.sum():.2f} kg (toml {BODY['mass_kg']}), torso {torso_mass():.2f}, "
          f"leg {leg_mass():.2f} x4, armature {motor.armature(ACT):.4f} kg m^2, hip h goal {h_goal:.3f} m")
    peak = 0.0
    for _ in range(int(seconds / m.opt.timestep)):
        v = drive(m, d, tgt, v)
        mujoco.mj_step(m, d)
        peak = max(peak, np.abs(d.ctrl).max())
    z = d.xpos[body][2]
    sl = [d.qpos[m.joint(f"{n}_spring").qposadr[0]] for n, _, _ in LEGS]
    print(f"after {seconds:.0f} s: body z {z:.3f} m, tilt {np.degrees(np.arccos(d.xmat[body][8])):.2f} deg, "
          f"spring {np.round(np.array(sl) * 1000, 1)} mm, peak |tau| {peak:.1f} Nm, bus {v:.1f} V")
    if abs(z - h_goal) > 0.08:
        raise SystemExit(f"stand failed: body at {z:.3f} m, goal ~{h_goal:.3f}")


if __name__ == "__main__":
    stand_check()
