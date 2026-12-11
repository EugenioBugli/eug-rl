from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg


_MODEL = Path(__file__).resolve().parent / "assets" / "lite3" / "Lite3.xml"
LITE3_JOINTS = (r"(FL|FR|HL|HR)_(HipX|HipY|Knee)_joint",)


def _robot_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(_MODEL))
    # mjlab's scene supplies the terrain and lighting.
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    for light in list(spec.worldbody.lights):
        spec.delete(light)
    # Replace the XML torque motors with position servos for joint targets.
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    return spec


def make_lite3_robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=_robot_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.31),
            joint_pos={
                r".*_HipX_joint": 0.0,
                r".*_HipY_joint": -0.8,
                r".*_Knee_joint": 1.6,
            },
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=LITE3_JOINTS,
                    stiffness=40.0,
                    damping=1.5,
                    effort_limit=30.0,
                ),
            ),
        ),
    )
