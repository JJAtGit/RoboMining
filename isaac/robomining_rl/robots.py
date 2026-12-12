"""Articulation configs built from the Gazebo URDFs.

Gains respect the stability limit of Gazebo's explicit PD at the mine's 2 ms physics step
(kd < I/dt and kp < I/dt^2 for the joint's reflected inertia I; the URDF/SDF has no rotor
armature). The tightest are the G1 ankle roll and wrist roll (I ~ 3.8e-4 kg m^2 -> kd < 0.19).
isaac/export_policy.py writes the same numbers into ``<robot>_policy_controllers.yaml``.
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


def _spawn(robot: str, self_collisions: bool = False) -> sim_utils.UsdFileCfg:
    return sim_utils.UsdFileCfg(
        usd_path=os.path.join(ASSETS, robot, "usd", robot, f"{robot}.usda"),
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=self_collisions,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            NewtonArticulationCfg(self_collision_enabled=self_collisions),
        ],
    )


QUAD_STAND = {
    ".*L_hip_joint": 0.1,
    ".*R_hip_joint": -0.1,
    "F[L,R]_thigh_joint": 0.8,
    "R[L,R]_thigh_joint": 1.0,
    ".*_calf_joint": -1.5,
}

GO2_CFG = ArticulationCfg(
    spawn=_spawn("go2"),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.4), joint_pos=QUAD_STAND),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            effort_limit_sim={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 45.43},
            stiffness=25.0,
            damping=0.5,
        ),
    },
)

A2_CFG = ArticulationCfg(
    spawn=_spawn("a2"),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5), joint_pos=QUAD_STAND),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            effort_limit_sim={".*_hip_joint": 120.0, ".*_thigh_joint": 120.0, ".*_calf_joint": 180.0},
            stiffness=80.0,
            damping=2.0,
        ),
    },
)

G1_CFG = ArticulationCfg(
    spawn=_spawn("g1"),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            ".*_elbow_joint": 0.9,
        },
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*_joint", ".*_knee_joint"],
            effort_limit_sim={".*_hip_pitch_joint": 88.0, ".*_hip_roll_joint": 139.0,
                              ".*_hip_yaw_joint": 88.0, ".*_knee_joint": 139.0},
            stiffness={".*_hip_.*_joint": 100.0, ".*_knee_joint": 150.0},
            damping={".*_hip_.*_joint": 2.5, ".*_knee_joint": 4.0},
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=35.0,
            stiffness={".*_ankle_pitch_joint": 40.0, ".*_ankle_roll_joint": 30.0},
            damping={".*_ankle_pitch_joint": 1.0, ".*_ankle_roll_joint": 0.1},
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_.*_joint"],
            effort_limit_sim={"waist_yaw_joint": 88.0, "waist_roll_joint": 35.0, "waist_pitch_joint": 35.0},
            stiffness=200.0,
            damping=5.0,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*_joint", ".*_elbow_joint"],
            effort_limit_sim=25.0,
            stiffness=40.0,
            damping=1.0,
        ),
        "wrists": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_.*_joint"],
            effort_limit_sim={".*_wrist_roll_joint": 25.0, ".*_wrist_(pitch|yaw)_joint": 5.0},
            stiffness=10.0,
            damping=0.1,
        ),
    },
)
