#acx_getup.py  Get-up task, second policy next to the sprinter
# Drops the robot in any orientation, it has to flip over and stand. ANYmal recovery paper (arXiv 1901.07517) did it as separate policies + a switch, one policy for everything learned badly.
# same robot, obs layout and actions as Acx-Sprint so a switch can swap policies without rebuilding obs. run with ACX_TASK=Acx-GetUp python run.py ...
import gymnasium as gym
import torch

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity import mdp

import acx_asset
import acx_task

H0 = acx_asset.hip_height()


def upright(env):
    """0 upside down, 1 flat on its feet. projected gravity z is -1 when upright"""
    return (1.0 - env.scene["robot"].data.projected_gravity_b.torch[:, 2]) / 2.0


def stand_height(env):
    """paid for body height near standing, only once it's the right way up or it learns to stand on its back"""
    h = env.scene["robot"].data.root_pos_w.torch[:, 2]
    return torch.exp(-((h - H0) / 0.1).square()) * upright(env).square()


def stand_pose(env):
    """joints near the stand pose, again only when upright. this is what makes it settle instead of twitching"""
    r = env.scene["robot"]
    q = r.data.joint_pos.torch - r.data.default_joint_pos.torch
    return torch.exp(-q.square().sum(dim=1) / 2.0) * upright(env).square()


@configclass
class AcxGetUpRewards:
    upright = RewTerm(func=upright, weight=1.0)
    stand_height = RewTerm(func=stand_height, weight=1.0)
    stand_pose = RewTerm(func=stand_pose, weight=0.5)
    # round 1 had these 5x lighter (lying still beat getting up), it learned to kip-flip at 19 rad/s. round 2 resumes it with full costs,
    # that's ANYmal's cost curriculum: learn the skill, then make it gentle. weights [M]
    torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-3)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    power = RewTerm(func=acx_task.motor_power, weight=-5.0e-5)
    spin = RewTerm(func=lambda env: env.scene["robot"].data.root_ang_vel_b.torch.square().sum(dim=1), weight=-0.05)   # round 3: was -0.02, it still flipped at 13 rad/s. 13 rad/s now costs ~8/step, a 3 rad/s roll 0.45
    slam = RewTerm(func=mdp.contact_forces, weight=-0.002, params={
        "threshold": 200.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["body", ".*_module", ".*_thigh"])})   # hitting the frame hard


@configclass
class AcxGetUpEnvCfg(acx_task.AcxSprintEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards = AcxGetUpRewards()   # after super, it sets the sprint weights by name
        self.episode_length_s = 8.0    # round 3: was 6, give it time to roll instead of rushing a flip [M]
        # no running: zero commands, no speed ladder
        cmd = self.commands.base_velocity
        cmd.class_type = UniformVelocityCommand
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
        cmd.rel_standing_envs = 1.0
        cmd.resampling_time_range = (10.0, 10.0)
        self.curriculum.speed = None
        # falling is the whole point, so only time and blow-ups end it
        self.terminations.base_contact = None
        self.terminations.bad_orientation = None
        # start: any orientation, dropped from 0.3-0.6 m above stand height, legs anywhere
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_with_random_orientation, mode="reset",
            params={"pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.3, 0.6)},
                    "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
                                       "roll": (-1.0, 1.0), "pitch": (-1.0, 1.0), "yaw": (-1.0, 1.0)}},
        )
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset, mode="reset",
            params={"position_range": (-1.0, 1.0), "velocity_range": (0.0, 0.0),
                    "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ab", ".*_hip", ".*_knee"])},
        )
        self.events.push_robot = None   # it's on the floor, kicks come in the sprint policy


@configclass
class AcxGetUpRunnerCfg(acx_task.AcxPPORunnerCfg):
    experiment_name = "acx_getup"


gym.register(id="Acx-GetUp", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:AcxGetUpEnvCfg", "rsl_rl_cfg_entry_point": f"{__name__}:AcxGetUpRunnerCfg",
                     "default_agent": "rsl_rl"})
