from tasks.velocity.obs import observe_gravity

def has_fallen(env, threshold=0.5):
    # -g_z = cos(inclinazione della base): sotto 0.5 la base è inclinata di più di 60°
    return -observe_gravity(env)[:, 2] < threshold
