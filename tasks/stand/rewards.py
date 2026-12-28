import torch
from tasks.stand.obs import observe_angular_velocity, observe_gravity, observe_joint_pos, observe_linear_velocity, observe_floating_position_world

# in ordine HipX, HipY, Knee
TARGET_POSE = (
    -0.21, -0.89, 1.68, # FL contact
     0.0,   0.3,  1.90, # FR swing (piede a ~18 cm da terra)
     0.0,  -1.87, 0.6,  # HL swing
     0.09, -0.88, 1.78, # HR contact
)

def penalty_lin_vel(env):
    return observe_linear_velocity(env).square().sum(dim=1)

def penalty_ang_vel(env):
    return observe_angular_velocity(env).square().sum(dim=1)

def reward_standing_feet(env):
    contact_flag = env.scene["feet_ground_contact"].data.found > 0
    target_contact_flag=torch.tensor([True, False, False, True], device=contact_flag.device)
    return (contact_flag == target_contact_flag).float().mean(dim=1)

def reward_exact_contacts(env):
    # 1 solo se FL e HR sono a terra e FR e HL sono sollevati
    return (reward_standing_feet(env) == 1.0).float()

def reward_horizontal_torso(env, std=0.25):
    g = observe_gravity(env)
    return torch.exp(- (g[:, 0].square() + g[:, 1].square()) / std**2)

def reward_desired_height(env, desired_height=0.27, std=0.05):
    height = observe_floating_position_world(env)[:, 2]
    return torch.exp( - (height - desired_height).square() / std**2)

def reward_target_pose(env, std=0.5):
    q = observe_joint_pos(env)
    target = torch.tensor(TARGET_POSE, device=q.device)
    return torch.exp(-(q-target).square().mean(dim=1)/std**2)

def reward_target_pose_fine(env, std=0.15):
    return reward_target_pose(env, std=std)

def penalty_feet_slip(env, asset_cfg):
    # i piedi a terra non devono strisciare
    contact = env.scene["feet_ground_contact"].data.found > 0
    foot_vel_xy = env.scene["robot"].data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
    return (foot_vel_xy.square().sum(dim=-1) * contact).sum(dim=1)
