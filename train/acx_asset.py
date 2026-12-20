#acx_asset.py  Acinonyx as an Isaac Lab articulation
# Same trick as Mac's mac_asset: MJCF from sim/acx.py, bake every body's mass + inertia into an explicit inertial, drop floor/motors, collision box on the body. shank springs become a passive implicit PD so they don't get counted twice.
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import acx  # noqa: E402  one source of truth: acinonyx.toml through sim/acx.py
import motor  # noqa: E402

from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from acx_actuator import AcxMotorCfg  # noqa: E402

XML = os.path.join(HERE, "out", "acx_isaac.xml" if acx.AB_RANGE == 0.5 else f"acx_isaac_ab{acx.AB_RANGE:g}.xml")   # what-if bodies get their own file, the runs share out/


def export(path=XML):
    """acx.mjcf() -> MJCF Isaac can import. fails loud if a body ends up without real mass"""
    xml = acx.mjcf()
    m = mujoco.MjModel.from_xml_string(xml)
    spec = mujoco.MjSpec.from_string(xml)
    for b in spec.bodies:
        if b.name in ("world", ""):
            continue
        i = m.body(b.name).id
        b.explicitinertial = True
        b.mass = float(m.body_mass[i])
        b.ipos = m.body_ipos[i].tolist()
        b.iquat = m.body_iquat[i].tolist()
        b.inertia = m.body_inertia[i].tolist()
    for g in list(spec.geoms):
        if (g.contype == 0 and g.conaffinity == 0) or g.name == "floor":
            spec.delete(g)
        else:
            g.mass = 0.0
    for j in spec.joints:          # spring lives in the implicit actuator below, not twice
        j.stiffness = [0.0, 0.0, 0.0]   # mujoco 3.x: [linear, poly, poly]
        j.damping = [0.0, 0.0, 0.0]
    for thing in list(spec.actuators) + list(spec.lights) + list(spec.materials) + list(spec.textures):
        spec.delete(thing)
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    m2 = spec.compile()
    bad = [m2.body(i).name for i in range(1, m2.nbody) if m2.body_mass[i] <= 1e-3 or (m2.body_inertia[i] <= 0).any()]
    if bad:
        raise ValueError(f"bodies without real mass/inertia, Newton will reject or blow up: {bad}")
    if abs(m2.body_mass[1:].sum() - m.body_mass[1:].sum()) > 1e-6:
        raise ValueError("total mass changed during export, something got dropped twice")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(spec.to_xml())
    return path, m2


def stand_pose():
    hip, knee = acx.stand_angles()
    return {".*_ab": 0.0, ".*_hip": hip, ".*_knee": knee, ".*_spring": 0.0}


def hip_height():
    return acx.EXT * (acx.UPPER + acx.LOWER) + acx.CON["foot_r_m"]


def robot_cfg(min_delay=0, max_delay=0):
    path, _ = export()
    leg = acx.LEG
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.MjcfFileCfg(asset_path=path, usd_dir=os.path.join(HERE, "out", "usd"),
                                    force_usd_conversion=False, fix_base=False, self_collision=True),   # legs went through each other and the body in training, MuJoCo never let them
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, hip_height() + 0.02), joint_pos=stand_pose()),
        soft_joint_pos_limit_factor=0.95,
        actuators={
            "legs": AcxMotorCfg(
                joint_names_expr=[".*_ab", ".*_hip"],
                stiffness=acx.KP, damping=acx.KD,
                actuator_effort_limit=acx.ACT["tau_peak"],
                actuator_velocity_limit=motor.w0(acx.ACT, acx.BUS["v_oc"]),   # full pack, no sag in here yet
                armature=motor.armature(acx.ACT),
                min_delay=min_delay, max_delay=max_delay,
            ),
            "knees": AcxMotorCfg(   # same motor behind the 1.42 belt: more torque, less speed
                joint_names_expr=[".*_knee"],
                stiffness=acx.KP, damping=acx.KD,
                actuator_effort_limit=acx.KNEE["tau_peak"],
                actuator_velocity_limit=motor.w0(acx.KNEE, acx.BUS["v_oc"]),
                armature=motor.armature(acx.KNEE),
                min_delay=min_delay, max_delay=max_delay,
            ),
            "springs": ImplicitActuatorCfg(   # passive: target stays 0, so this IS the shank spring
                joint_names_expr=[".*_spring"],
                stiffness=leg["spring_k_nm"], damping=leg["spring_c_nsm"], actuator_effort_limit=1.0e4,
            ),
        },
    )


if __name__ == "__main__":
    p, mm = export()
    print(f"-> {p}")
    for i in range(1, mm.nbody):
        print(f"  {mm.body(i).name:9s} {mm.body_mass[i]:7.3f} kg  I {np.round(mm.body_inertia[i], 5)}")
    print(f"total {mm.body_mass[1:].sum():.2f} kg, {mm.njnt} joints, {mm.ngeom} collision geoms")
