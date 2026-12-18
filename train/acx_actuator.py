#acx_actuator.py  RS04 in Isaac Lab
# Copy of Mac's MacMotor (MCFD stays read only): PD, then the back-EMF clip from sim/motor.py, latency + strength roll per env.
import torch
import warp as wp
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.utils import configclass


class AcxMotor(DelayedPDActuator):
    """same clip as motor.clip: full torque at standstill, pushing torque gone at w0, forced braking past it.
    strength scales the curve but the real cap always wins"""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.strength = torch.ones(self._num_envs, 1, device=self._device)

    def reset(self, env_ids=None, env_mask=None):
        super().reset(env_ids, env_mask)
        lo, hi = self.cfg.strength_range
        roll = torch.empty(self._num_envs, 1, device=self._device).uniform_(lo, hi)
        if env_mask is not None:
            self.strength = torch.where(wp.to_torch(env_mask).view(-1, 1).bool(), roll, self.strength)
        else:
            idx = slice(None) if env_ids is None else env_ids
            self.strength[idx] = roll[idx]

    def _clip_effort(self, effort, joint_vel):
        cap = self.actuator_effort_limit * self.strength.clamp(max=1.0)
        r = joint_vel / self.actuator_velocity_limit
        hi = torch.clamp(cap * (1 - r), -cap, cap)
        lo = torch.clamp(cap * (-1 - r), -cap, cap)
        self.applied_effort = torch.clamp(effort, lo, hi)
        return self.applied_effort


@configclass
class AcxMotorCfg(DelayedPDActuatorCfg):
    class_type: type = AcxMotor
    strength_range: tuple[float, float] = (0.9, 1.1)
