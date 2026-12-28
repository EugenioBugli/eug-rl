import torch
from tasks.stand.obs import observe_angular_velocity, observe_gravity, observe_joint_pos, observe_linear_velocity, observe_floating_position_world

# in ordine HipX, HipY, Knee
TARGET_POSE = (
    -0.21, -0.89, 1.68, # FL contact
     0.0,   0.3,  1.27, # FR swing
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