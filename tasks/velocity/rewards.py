from tasks.velocity.obs import observe_angular_velocity, observe_gravity, observe_linear_velocity

def reward_upright(env):
    return -observe_gravity(env)[:, 2]

def penalty_lin_vel_z(env):
    # la base non deve rimbalzare su e giù
    return observe_linear_velocity(env)[:, 2].square()

def penalty_ang_vel_xy(env):
    # la base non deve oscillare in roll/pitch
    return observe_angular_velocity(env)[:, :2].square().sum(dim=1)
