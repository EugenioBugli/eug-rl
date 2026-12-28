def observe_gravity(env):
    return env.scene["robot"].data.projected_gravity_b

def observe_linear_velocity(env):
    return env.scene["robot"].data.root_link_lin_vel_b

def observe_angular_velocity(env):
    return env.scene["robot"].data.root_link_ang_vel_b

def observe_joint_pos(env):
    return env.scene["robot"].data.joint_pos

def get_joint_distance(env):
    return observe_joint_pos(env) - env.scene["robot"].data.default_joint_pos

def observe_joint_vel(env):
    return env.scene["robot"].data.joint_vel

def observe_floating_position_world(env):
    return env.scene["robot"].data.root_link_pos_w
