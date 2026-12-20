#acx_task.py  Acinonyx sprint task for Isaac Lab
# Flat, straight ahead, speed curriculum. policy sees a gait clock and gets paid for following the flying trot from sim/trot_ref.py early on, the imitation fades as speed climbs so speed wins in the end.
import gymnasium as gym
import os
import sys
import numpy as np
import torch

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg

import acx_asset
from acx_asset import acx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
import trot_ref  # noqa: E402

S = acx.SIM
SUBSTEPS = S["substeps"]
SIM_DT = S["physics_dt"] * SUBSTEPS          # 2 ms actuator step like Mac
DECIMATION = round(1.0 / (S["policy_hz"] * SIM_DT))   # 50 Hz policy
LATENCY = 0.020
ACS_DV = 1.0                                 # BP2 RL paper (arXiv 2609.13289) eq 8: next speed command within 1 m/s of where the body is
V_START = float(os.environ.get("ACX_V_START", 2.0))   # set it when resuming, or the ladder climbs from 2 again
V_MAX = 18.0                                 # 2D says 17.56 at 35.77 kg (v4 parts), let the curriculum find where 3D stops
REF_N = 200                                  # trot table samples per stride


def _ref_table():
    """trot ref sampled over one stride -> (REF_N, 8) tensor in acx.JOINTS order + its period. fails loud if colloc never ran"""
    if not trot_ref.SRC.exists():
        raise SystemExit(f"no trot ref at {trot_ref.SRC}, run model/colloc.py acx sweep 4 1 8 first")
    r = np.load(trot_ref.SRC, allow_pickle=True).item()
    period, f = trot_ref.ref_fn(r)
    tab = np.stack([f(t) for t in np.linspace(0, period, REF_N, endpoint=False)])
    return torch.tensor(tab, dtype=torch.float32), period


REF, PERIOD = _ref_table()
_jids = {}
GAIT_SET = os.environ.get("ACX_GAIT_SET")   # e.g. heph_v4_462: the 2D gait ladder from colloc.py, one gait per speed


def _ladder():
    """(K, REF_N, 8) gait tables + their speeds. each one stretched over the same clock phase, so obs never change.
    the 2D solver keeps every gait inside the motor limits, the policy was overspeeding the knee 36% without a guide above 8 m/s"""
    if not GAIT_SET:
        return None, None
    fs = sorted(trot_ref.SRC.parent.joinpath("gaits").glob(f"{GAIT_SET}_*.npy"))
    if not fs:
        raise SystemExit(f"ACX_GAIT_SET={GAIT_SET} but no out/gaits/{GAIT_SET}_*.npy, run colloc.py sweep with ACX_GAITS first")
    tabs, vs = [], []
    for f in fs:
        r = np.load(f, allow_pickle=True).item()
        per, fn = trot_ref.ref_fn(r)
        tabs.append(np.stack([fn(x * per) for x in np.linspace(0, 1, REF_N, endpoint=False)]))
        vs.append(float(r["v"]))
    print(f"[acx] gait ladder {GAIT_SET}: {len(vs)} gaits, {vs[0]:.1f}..{vs[-1]:.1f} m/s")
    return torch.tensor(np.stack(tabs), dtype=torch.float32), torch.tensor(vs, dtype=torch.float32)


LADDER, LADDER_V = _ladder()


def phase(env):
    return (env.episode_length_buf * env.step_dt / PERIOD) % 1.0


def clock_obs(env):
    p = 2 * torch.pi * phase(env)
    return torch.stack([torch.sin(p), torch.cos(p)], dim=1)


def trot_imitation(env, std=0.5, fade_v=8.0, command_name="base_velocity"):
    """exp(-|q - ref|^2 / std^2) on the 8 driven joints. faded out linearly up to fade_v m/s commanded:
    the ref is a teacher, not the goal. weights + fade are a first guess, Madis tune these"""
    r = env.scene["robot"]
    if "ids" not in _jids:
        _jids["ids"] = r.find_joints(acx.JOINTS, preserve_order=True)[0]
        _jids["ref"] = REF.to(env.device)
        if LADDER is not None:
            _jids["lad"], _jids["lad_v"] = LADDER.to(env.device), LADDER_V.to(env.device)
    idx = (phase(env) * REF_N).long() % REF_N
    v_cmd = env.command_manager.get_command(command_name)[:, 0]
    if LADDER is None:
        ref, fade = _jids["ref"][idx], (1 - v_cmd / fade_v).clamp(0.0, 1.0)
    else:   # nearest gait on the ladder, no fade: the guide matters most at the top
        k = (v_cmd[:, None] - _jids["lad_v"][None]).abs().argmin(dim=1)
        ref, fade = _jids["lad"][k, idx], 1.0
    err = (r.data.joint_pos.torch[:, _jids["ids"]] - ref).square().sum(dim=1)
    return torch.exp(-err / std**2) * fade


def speed_levels(env, env_ids, term="track_lin_vel_xy_exp", step=0.25, good=0.8):
    """push the top commanded speed up once tracking is decent. every finished episode counts, judged once per episode length.
    Mac's modulo gate (judge only on step % episode length == 0) never fired in 400 iterations here, stuck at 2 m/s"""
    rng = env.command_manager.get_term("base_velocity").cfg.ranges
    if not isinstance(env_ids, slice) and len(env_ids) == 0:
        return rng.lin_vel_x[1]
    st = env.__dict__.setdefault("_acx_speed", [0.0, 0, 0])   # tracking sum, episodes, step of the last judgement
    done = env.reward_manager._episode_sums[term][env_ids] / env.max_episode_length_s
    st[0] += float(done.sum())
    st[1] += done.numel()
    if env.common_step_counter - st[2] < env.max_episode_length:
        return rng.lin_vel_x[1]
    if st[0] / st[1] > good * env.reward_manager.get_term_cfg(term).weight:
        rng.lin_vel_x = (rng.lin_vel_x[0], min(rng.lin_vel_x[1] + step, V_MAX))
    st[:] = [0.0, 0, env.common_step_counter]
    return rng.lin_vel_x[1]



class AcsCommand(UniformVelocityCommand):
    """BP2's adaptive command scheduling: sample like normal, then clamp forward speed to body speed +- ACS_DV.
    random 0..8 m/s commands from a standstill are impossible, so it either chases them and falls or learns to ignore them. we hit that wall at 7"""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        v = self.robot.data.root_lin_vel_b.torch[env_ids, 0]
        self.vel_command_b[env_ids, 0] = torch.clamp(self.vel_command_b[env_ids, 0], v - ACS_DV, v + ACS_DV).clamp(min=0.0)



def yaw_rate(env):
    """wz^2, BP2 stage 2. it veered off heading above 6 m/s without it"""
    return env.scene["robot"].data.root_ang_vel_b.torch[:, 2].square()


def abad_mirror(env):
    """(left ab + right ab)^2 per body end, BP2 stage 2. same +x axis both sides so a symmetric splay sums to 0"""
    r = env.scene["robot"]
    if "ab" not in _jids:
        _jids["ab"] = r.find_joints(["FL_ab", "FR_ab", "RL_ab", "RR_ab"], preserve_order=True)[0]
    q = r.data.joint_pos.torch[:, _jids["ab"]]
    return (q[:, 0] + q[:, 1]).square() + (q[:, 2] + q[:, 3]).square()


def motor_power(env):
    r = env.scene["robot"].data
    return (r.applied_torque.torch * r.joint_vel.torch).clamp(min=0).sum(dim=1)


def blew_up(env, limit=80.0, v_body=25.0):
    """NaN or a sim gone haywire: joints past 80 rad/s (w0 is 26) or body past 25 m/s. reset it before it poisons PPO"""
    r = env.scene["robot"].data
    st = torch.cat([r.root_pos_w.torch, r.root_lin_vel_b.torch, r.joint_pos.torch, r.joint_vel.torch], dim=1)
    return (~torch.isfinite(st).all(dim=1) | (r.joint_vel.torch.abs() > limit).any(dim=1)
            | (r.root_lin_vel_b.torch.norm(dim=1) > v_body))


@configclass
class AcxRewards(RewardsCfg):
    base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-20.0, params={"target_height": acx_asset.hip_height()})   # BP2 stage 2, was -10
    termination = RewTerm(func=mdp.is_terminated, weight=-200.0)   # Mac lesson: without it falling early is the best policy
    trot = RewTerm(func=trot_imitation, weight=1.0)
    motor_power = RewTerm(func=motor_power, weight=-5.0e-5)        # ~3 kW sprinting costs ~0.15/s, tracking pays 2
    # BP2 RL paper (arXiv 2609.13289) Table I stage 2, the >6 m/s part. their ab/ad hold-straight term goes, the mirror one replaces it
    yaw_rate = RewTerm(func=yaw_rate, weight=-0.5)
    abad_mirror = RewTerm(func=abad_mirror, weight=-0.5)
    feet_slide = RewTerm(func=mdp.feet_slide, weight=-0.01, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_toe"), "asset_cfg": SceneEntityCfg("robot", body_names=".*_toe")})


@configclass
class AcxSprintEnvCfg(LocomotionVelocityRoughEnvCfg):
    rewards: AcxRewards = AcxRewards()

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = SIM_DT
        self.decimation = DECIMATION
        self.sim.render_interval = DECIMATION
        mj = self.sim.physics.newton_mjwarp
        mj.num_substeps = SUBSTEPS
        mj.solver_cfg.njmax = 200
        mj.solver_cfg.nconmax = 64
        self.sim.physics.default = mj
        self.sim.use_newton_actuators = False   # AcxMotor clip stays in Python
        # scene
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.curriculum.terrain_levels = None
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"
        self.scene.robot = acx_asset.robot_cfg(min_delay=0, max_delay=round(LATENCY / SIM_DT))
        # obs: Mac's set + gait clock. no lin vel, a real robot doesn't get it for free
        P = self.observations.policy
        P.base_lin_vel = None
        P.height_scan = None
        P.gait_clock = ObsTerm(func=clock_obs)
        for term in ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"):
            getattr(P, term).clip = (-100.0, 100.0)
        # actions: ab/ad + hip + knee, springs are passive
        self.actions.joint_pos.joint_names = [".*_ab", ".*_hip", ".*_knee"]
        self.actions.joint_pos.scale = {".*_ab": 0.15, ".*_hip": 0.5, ".*_knee": 0.5}   # trot ref swings ~1 rad, ab/ad only needs a little
        # commands: straight ahead, it's a sprinter
        r = self.commands.base_velocity.ranges
        r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = (0.0, V_START), (0.0, 0.0), (-0.3, 0.3)
        cmd = self.commands.base_velocity
        cmd.heading_command = False
        cmd.rel_heading_envs = 0.0
        cmd.rel_standing_envs = 0.02
        cmd.class_type = AcsCommand
        cmd.resampling_time_range = (1.0, 2.0)   # ACS climbs 1 m/s per resample, 20 s episode needs ~15 of them to reach top speed [M]
        self.curriculum.speed = CurrTerm(func=speed_levels)
        if GAIT_SET:   # policy sits ~0.7 rad/joint off the 2D gait, at std 0.5 that pays exactly 0 = no signal. 2.0 pays ~0.24 and climbs as it gets closer
            self.rewards.trot.params["std"] = 2.0
        # rewards
        R = self.rewards
        R.track_lin_vel_xy_exp.weight = 2.0
        R.track_lin_vel_xy_exp.params["std"] = 1.5            # 12 m/s targets, Mac's 1.0 was for 4
        R.track_ang_vel_z_exp.weight = 0.5
        R.flat_orientation_l2.weight = -100.0               # BP2 stage 2, was -2.5
        R.ang_vel_xy_l2.weight = -0.5                       # BP2 stage 2, Isaac default -0.05
        R.dof_torques_l2.weight = -1.0e-6                    # power term does the real work
        R.action_rate_l2.weight = -0.01
        R.dof_acc_l2.weight = -1.0e-7
        R.dof_pos_limits.weight = -1.0
        R.feet_air_time.weight = 0.5
        R.feet_air_time.params["sensor_cfg"].body_names = ".*_toe"
        R.feet_air_time.params["threshold"] = 0.07          # flight phase in the 2D gait is ~0.075 s
        R.undesired_contacts.params["sensor_cfg"].body_names = ".*_thigh"
        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "body"
        self.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
        self.terminations.blew_up = DoneTerm(func=blew_up)
        # domain randomisation, friction per the toml: never infinite, 0.7..1.0
        self.events.physics_material.params["static_friction_range"] = (0.7, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.9)
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass, mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "mass_distribution_params": (0.9, 1.1),
                    "operation": "scale", "distribution": "uniform"},
        )
        self.events.base_com.params["asset_cfg"].body_names = "body"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "body"
        # kicks. legged_gym's standard is +-1 m/s every 15 s, sideways goes harder + a yaw twist and way more often, it's the stability round [M]
        self.events.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.5, 1.5), "yaw": (-1.0, 1.0)}
        self.events.push_robot.interval_range_s = (4.0, 8.0)
        self.events.reset_robot_joints.params["position_range"] = (0.95, 1.05)


@configclass
class AcxPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "acx_sprint"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(hidden_dims=[256, 128, 128], activation="elu", obs_normalization=False,
                             distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
        num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
        gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0,
    )


gym.register(id="Acx-Sprint", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:AcxSprintEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:AcxPPORunnerCfg",
                     "default_agent": "rsl_rl"})
