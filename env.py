import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.envs.mdp.terminations import time_out

from lite3 import LITE3_JOINTS, make_lite3_robot_cfg

def observe_gravity(env):
    return env.scene["robot"].data.projected_gravity_b

def observe_angular_velocity(env):
    return env.scene["robot"].data.root_link_ang_vel_b

def observe_joint_pos(env):
    return env.scene["robot"].data.joint_pos

def get_joint_distance(env):
    return observe_joint_pos(env) - env.scene["robot"].data.default_joint_pos

def observe_joint_vel(env):
    return env.scene["robot"].data.joint_vel

def reward_upright(env):
    return -observe_gravity(env)[:, 2]

def has_fallen(env):
    return reward_upright(env) < 0.5

def make_env_cfg(num_envs=1):
    return ManagerBasedRlEnvCfg(
        sim=SimulationCfg(njmax=150),
        scene=SceneCfg(
            num_envs=num_envs,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": make_lite3_robot_cfg()},
        ),
        actions={
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=LITE3_JOINTS,
                scale=0.25,
                use_default_offset=True,
            ),
        },
        observations={
            "actor": ObservationGroupCfg(
                terms={
                    "gravity": ObservationTermCfg(func=observe_gravity),
                    "difference_jp_nc": ObservationTermCfg(func=get_joint_distance),
                    "angular_velocity": ObservationTermCfg(func=observe_angular_velocity),
                    "joint_vel": ObservationTermCfg(func=observe_joint_vel),
                },
            )
        },
        rewards={
            "upright": RewardTermCfg(func=reward_upright, weight=1.0)
        },
        terminations={
            "fallen": TerminationTermCfg(func=has_fallen),
            "timeout": TerminationTermCfg(func=time_out, time_out=True)
        },
        decimation=4,
        episode_length_s=5.0,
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
