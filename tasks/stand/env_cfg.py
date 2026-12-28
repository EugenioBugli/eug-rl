import math

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.curriculums import reward_curriculum
from mjlab.envs.mdp.events import reset_joints_by_offset, reset_root_state_uniform
from mjlab.envs.mdp.observations import generated_commands, last_action
from mjlab.envs.mdp.rewards import action_rate_l2, flat_orientation_l2, is_terminated, joint_vel_l2
from mjlab.envs.mdp.terminations import time_out
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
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
from tasks.stand.events import reset_some_to_target_pose
from tasks.stand.obs import (
    get_joint_distance,
    observe_angular_velocity,
    observe_gravity,
    observe_joint_vel,
    observe_linear_velocity,
)
from tasks.stand.rewards import (
    penalty_lin_vel,
    penalty_ang_vel,
    penalty_feet_slip,
    reward_exact_contacts,
    reward_standing_feet,
    reward_horizontal_torso,
    reward_desired_height,
    reward_target_pose,
    reward_target_pose_fine,
)
from tasks.stand.terminations import has_fallen, nonfoot_contact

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
                        mode="body", pattern=r"(FL|FR|HL|HR)_FOOT", entity="robot"
                    ),
                    secondary=ContactMatch(mode="body", pattern="terrain"),
                    fields=("found", "force"),
                    reduce="netforce",  # somma tutti i contatti del piede in una forza netta
                    num_slots=1,
                    track_air_time=True,  # tempo in aria / a terra per piede (per feet_air_time)
                ),
                # tutto ciò che non è un piede: in appoggio su due zampe non deve toccare terra
                ContactSensorCfg(
                    name="nonfoot_ground_contact",
                    primary=ContactMatch(
                        mode="body", pattern=r"TORSO|(FL|FR|HL|HR)_(HIP|THIGH|SHANK)", entity="robot"
                    ),
                    secondary=ContactMatch(mode="body", pattern="terrain"),
                    fields=("found",),
                    reduce="none",
                    num_slots=1,
                ),
            ),
        ),
        actions={
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=LITE3_JOINTS,
                scale={r"(FL|HR)_.*": 0.25, r"(FR|HL)_.*": 0.5},
                use_default_offset=True,
            ),
        },
        commands={
        },
        observations={
            "actor": ObservationGroupCfg(
                # dim 3+3+3+3 + 12+12+12 = 48
                terms={
                    "linear_velocity": ObservationTermCfg(func=observe_linear_velocity),
                    "angular_velocity": ObservationTermCfg(func=observe_angular_velocity),
                    "gravity": ObservationTermCfg(func=observe_gravity),
                    "difference_jp_nc": ObservationTermCfg(func=get_joint_distance),
                    "joint_vel": ObservationTermCfg(func=observe_joint_vel),
                    "last_action": ObservationTermCfg(func=last_action),
                },
            )
        },
        rewards={
            # i reward sono moltiplicati per dt (0.02): -100 vale -2 una tantum
            "terminated": RewardTermCfg(func=is_terminated, weight=-100.0),
            "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.1),
            "penalty_lin_vel": RewardTermCfg(func=penalty_lin_vel, weight=-2.0),
            "penalty_ang_vel": RewardTermCfg(func=penalty_ang_vel, weight=-0.05),
            # senza questi due la policy vibra a 10 Hz e scivola sui piedi per restare in equilibrio
            "joint_vel": RewardTermCfg(func=joint_vel_l2, weight=-0.005),
            "feet_slip": RewardTermCfg(
                func=penalty_feet_slip,
                weight=-2.0,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=r"(FL|FR|HL|HR)_FOOT")},
            ),
            "reward_standing_feet": RewardTermCfg(func=reward_standing_feet, weight=2.0),
            # tutto o niente: con la sola media conviene tenere giù un terzo piede
            "reward_exact_contacts": RewardTermCfg(func=reward_exact_contacts, weight=4.0),
            "reward_horizontal_torso": RewardTermCfg(func=reward_horizontal_torso, weight=0.5),
            "reward_desired_height": RewardTermCfg(func=reward_desired_height, weight=0.5),
            "reward_target_pose": RewardTermCfg(func=reward_target_pose, weight=3.0),
            "reward_target_pose_fine": RewardTermCfg(func=reward_target_pose_fine, weight=2.0),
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
            # va dopo gli altri due reset, che sovrascrive per una parte degli env
            "reset_target_pose": EventTermCfg(
                func=reset_some_to_target_pose,
                mode="reset",
                params={"probability": 0.5},
            ),
        },
        # penalità leggere finché impara a stare in piedi (se no gli conviene cadere subito),
        # poi forti: altrimenti resta un tremolio piccolo a ~9 Hz che non costa quasi nulla.
        # gli step sono per env: 7200 = 300 iterazioni da 24 step
        curriculum={
            "joint_vel_weight": CurriculumTermCfg(
                func=reward_curriculum,
                params={
                    "reward_name": "joint_vel",
                    "stages": [{"step": 0, "weight": -0.005}, {"step": 7200, "weight": -0.1}],
                },
            ),
            "action_rate_weight": CurriculumTermCfg(
                func=reward_curriculum,
                params={
                    "reward_name": "action_rate",
                    "stages": [{"step": 0, "weight": -0.1}, {"step": 7200, "weight": -0.3}],
                },
            ),
        },
        terminations={
            "fallen": TerminationTermCfg(func=has_fallen, params={"threshold": 0.94}),
            # senza questa la policy si inginocchia sulla tibia HR invece di stare in equilibrio
            "nonfoot_contact": TerminationTermCfg(func=nonfoot_contact),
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
    finally:
        env.close()
