import math

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.events import reset_joints_by_offset, reset_root_state_uniform
from mjlab.envs.mdp.observations import generated_commands, last_action
from mjlab.envs.mdp.rewards import action_rate_l2, flat_orientation_l2
from mjlab.envs.mdp.terminations import time_out
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import (
    UniformVelocityCommandCfg,
    feet_air_time,
    track_angular_velocity,
    track_linear_velocity,
)
from mjlab.terrains import TerrainEntityCfg

from lite3 import LITE3_JOINTS, make_lite3_robot_cfg
from tasks.velocity.obs import (
    get_joint_distance,
    observe_angular_velocity,
    observe_gravity,
    observe_joint_vel,
    observe_linear_velocity,
)
from tasks.velocity.rewards import penalty_ang_vel_xy, penalty_lin_vel_z
from tasks.velocity.terminations import has_fallen


def make_env_cfg(num_envs=1):
    return ManagerBasedRlEnvCfg(
        # 0.005 s * decimation 4 -> policy a 50 Hz
        sim=SimulationCfg(njmax=150, mujoco=MujocoCfg(timestep=0.005)),
        scene=SceneCfg(
            num_envs=num_envs,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": make_lite3_robot_cfg()},
            sensors=(
                ContactSensorCfg(
                    name="feet_ground_contact",
                    primary=ContactMatch(
                        mode="subtree", pattern=r"(FL|FR|HL|HR)_SHANK", entity="robot"
                    ),
                    secondary=ContactMatch(mode="body", pattern="terrain"),
                    fields=("found", "force"),
                    reduce="netforce",  # somma tutti i contatti del piede in una forza netta
                    num_slots=1,
                    track_air_time=True,  # tempo in aria / a terra per piede (per feet_air_time)
                ),
            ),
        ),
        actions={
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=LITE3_JOINTS,
                scale=0.25,
                use_default_offset=True,
            ),
        },
        # comando (vx, vy, wz) nel frame del corpo, campionato per ogni env
        # viene ricampionato ogni 3-8 s. Il 10% degli env riceve comando nullo (stare fermi).
        commands={
            "twist": UniformVelocityCommandCfg(
                entity_name="robot",
                resampling_time_range=(3.0, 8.0),
                rel_standing_envs=0.1,
                rel_heading_envs=0.0,
                heading_command=False,
                debug_vis=True,
                ranges=UniformVelocityCommandCfg.Ranges(
                    lin_vel_x=(-1.0, 1.0),
                    lin_vel_y=(-0.5, 0.5),
                    ang_vel_z=(-1.0, 1.0),
                ),
            ),
        },
        observations={
            "actor": ObservationGroupCfg(
                # dim 3+3+3+3 + 12+12+12 = 48
                terms={
                    "linear_velocity": ObservationTermCfg(func=observe_linear_velocity),
                    "angular_velocity": ObservationTermCfg(func=observe_angular_velocity),
                    "gravity": ObservationTermCfg(func=observe_gravity),
                    "command": ObservationTermCfg(
                        func=generated_commands, params={"command_name": "twist"}
                    ),
                    "difference_jp_nc": ObservationTermCfg(func=get_joint_distance),
                    "joint_vel": ObservationTermCfg(func=observe_joint_vel),
                    "last_action": ObservationTermCfg(func=last_action),
                },
            )
        },
        rewards={
            "track_lin_vel": RewardTermCfg(
                func=track_linear_velocity,
                weight=2.0,
                params={"command_name": "twist", "std": math.sqrt(0.25)},
            ),
            "track_ang_vel": RewardTermCfg(
                func=track_angular_velocity,
                weight=1.0,
                params={"command_name": "twist", "std": math.sqrt(0.5)},
            ),
            "lin_vel_z": RewardTermCfg(func=penalty_lin_vel_z, weight=-2.0),
            "ang_vel_xy": RewardTermCfg(func=penalty_ang_vel_xy, weight=-0.05),
            "flat_orientation": RewardTermCfg(func=flat_orientation_l2, weight=-1.0),
            "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.01),
            # +1 per ogni piede in aria da 0.05-0.5 s,
            # attiva solo se il comando è > 0.5 quindi non dovrebbe marciare da fermo
            "feet_air_time": RewardTermCfg(
                func=feet_air_time,
                weight=0.5,
                params={
                    "sensor_name": "feet_ground_contact",
                    "threshold_min": 0.05,
                    "threshold_max": 0.5,
                    "command_name": "twist",
                    "command_threshold": 0.1,
                },
            ),
        },
        events={
            "reset_base": EventTermCfg(
                func=reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {
                        "x": (-0.5, 0.5),
                        "y": (-0.5, 0.5),
                        "yaw": (-math.pi, math.pi),
                    },
                    "velocity_range": {},
                },
            ),
            # senza questo i giunti ripartono da qpos0 (gambe tese dentro il pavimento)
            # e il robot viene sparato in aria a ogni reset
            "reset_joints": EventTermCfg(
                func=reset_joints_by_offset,
                mode="reset",
                params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
            ),
        },
        terminations={
            "fallen": TerminationTermCfg(func=has_fallen),
            "timeout": TerminationTermCfg(func=time_out, time_out=True),
        },
        decimation=4,
        episode_length_s=20.0,
        auto_reset=True,
    )


if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(make_env_cfg(), device=device)
    try:
        obs, _ = env.reset()
        actions = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim),
            device=env.device,
        )
        obs, reward, terminated, truncated, _ = env.step(actions)
        print(f"Actor input shape:  {tuple(obs['actor'].shape)}, Actor output shape: {tuple(actions.shape)}")
        print(f"Command: {env.command_manager.get_command('twist')}")
    finally:
        env.close()
