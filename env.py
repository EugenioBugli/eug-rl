import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg

from lite3 import LITE3_JOINTS, make_lite3_robot_cfg


def make_env_cfg(num_envs=1):
    return ManagerBasedRlEnvCfg(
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
        decimation=4,
        episode_length_s=5.0,
        auto_reset=False,
    )


if __name__ == "__main__":
    env = ManagerBasedRlEnv(make_env_cfg(), device="cuda:0")
    try:
        env.reset()
        actions = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim),
            device=env.device,
        )
        obs, reward, terminated, truncated, _ = env.step(actions)
        print(actions.shape, reward.tolist(), terminated.tolist(), truncated.tolist())
    finally:
        env.close()
