import math

import torch
from mjlab.envs.mdp.events import reset_root_state_uniform

from tasks.stand.rewards import TARGET_POSE

# altezza della base nella posa target (0.27) meno quella di default (0.31)
TARGET_HEIGHT_OFFSET = -0.039

def reset_some_to_target_pose(env, env_ids, probability=0.5):
    """Una parte degli env riparte già in posa target, in appoggio su FL e HR.

    Così la policy si allena da subito sull'equilibrio, invece di doverlo scoprire
    partendo da quattro zampe (e fermarsi su tre).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids[torch.rand(len(env_ids), device=env.device) < probability]
    if len(ids) == 0:
        return
    z = TARGET_HEIGHT_OFFSET
    reset_root_state_uniform(
        env,
        ids,
        pose_range={"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (z, z), "yaw": (-math.pi, math.pi)},
        velocity_range={},
    )
    joint_pos = torch.tensor(TARGET_POSE, device=env.device).repeat(len(ids), 1)
    env.scene["robot"].write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=ids)
