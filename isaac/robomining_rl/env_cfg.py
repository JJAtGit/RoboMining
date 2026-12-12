"""Velocity-tracking environments for the RoboMining Go2, A2 and G1.

Based on Isaac Lab's ``core/velocity`` locomotion task, changed for the mine:

* blind (no height scan): Gazebo has no height map sensor on these robots;
* gentle terrain: flat ground, small bumps and slopes up to ~14 deg (the haul road is a
  10 % grade, ~5.7 deg);
* friction and mass randomisation plus pushes, for sim-to-sim transfer to Gazebo (DART);
* the robot's joint order and observation layout are written to
  ``assets/<robot>/policy_io.json`` at start-up, for the Gazebo policy node.
"""
import json
import os

import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg

from .robots import A2_CFG, ASSETS, G1_CFG, GO2_CFG

MINE_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=16,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.25),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.25, noise_range=(0.0, 0.04), noise_step=0.01, border_width=0.25
        ),
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.25, slope_range=(0.0, 0.25), platform_width=2.0, border_width=0.25
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.25, slope_range=(0.0, 0.25), platform_width=2.0, border_width=0.25
        ),
    },
)


def write_policy_io(env, env_ids, robot: str):
    """Startup event: record what the Gazebo policy node needs to rebuild the observation."""
    art = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    obs = env.observation_manager
    io = {
        "robot": robot,
        "joint_names": list(art.joint_names),
        "action_joint_names": list(term._joint_names),
        "action_scale": float(env.cfg.actions.joint_pos.scale),
        "default_joint_pos": art.data.default_joint_pos[0].cpu().tolist(),
        "stiffness": art.data.joint_stiffness[0].cpu().tolist(),
        "damping": art.data.joint_damping[0].cpu().tolist(),
        "obs_terms": list(obs.active_terms["policy"]),
        "obs_dims": [list(d) for d in obs.group_obs_term_dim["policy"]],
        "policy_dt": env.step_dt,
    }
    with open(os.path.join(ASSETS, robot, "policy_io.json"), "w") as f:
        json.dump(io, f, indent=1)


class _Base(LocomotionVelocityRoughEnvCfg):
    robot_name = ""

    def setup_common(self, base_body: str):
        # blind policy on gentle terrain
        self.scene.terrain.terrain_generator = MINE_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 2
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        # the importer nests links under Geometry/<parent>/..., not directly under Robot/
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"
        # randomisation for Gazebo transfer
        self.events.physics_material.params["static_friction_range"] = (0.5, 1.25)
        self.events.physics_material.params["dynamic_friction_range"] = (0.4, 1.0)
        self.events.add_base_mass.params["asset_cfg"].body_names = base_body
        self.events.base_com.params["asset_cfg"].body_names = base_body
        self.events.base_external_force_torque.params["asset_cfg"].body_names = base_body
        self.events.write_policy_io = EventTerm(
            func=write_policy_io, mode="startup", params={"robot": self.robot_name}
        )


@configclass
class Go2EnvCfg(_Base):
    robot_name = "go2"

    def __post_init__(self):
        super().__post_init__()
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 200
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 80
        self.scene.robot = GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.setup_common("base")
        self.actions.joint_pos.scale = 0.25
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.6, 0.6)
        # rewards (Isaac Lab Go2 + its flat-terrain settings)
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_calf"
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_thigh"
        self.rewards.dof_torques_l2.weight = -0.0002
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.flat_orientation_l2.weight = -2.5
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"


@configclass
class A2EnvCfg(_Base):
    robot_name = "a2"

    def __post_init__(self):
        super().__post_init__()
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 200
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 80
        self.scene.robot = A2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.setup_common("base_link")
        self.actions.joint_pos.scale = 0.25
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.6, 0.6)
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_calf"
        self.rewards.feet_air_time.weight = 0.25
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_thigh"
        self.rewards.dof_torques_l2.weight = -2.0e-5
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.flat_orientation_l2.weight = -2.5
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base_link"
        # Turning on the spot (which the fleet does before driving off) and switching
        # between commands were fragile in Gazebo: train more of both, and on lower friction
        # than Gazebo's default 1.0. Fine-tuned from the first A2 run (isaac/README.md).
        self.commands.base_velocity.rel_heading_envs = 0.3  # the rest get direct wz commands
        self.commands.base_velocity.rel_standing_envs = 0.1
        self.commands.base_velocity.resampling_time_range = (4.0, 8.0)
        self.events.physics_material.params["static_friction_range"] = (0.4, 1.25)
        self.events.physics_material.params["dynamic_friction_range"] = (0.3, 1.0)


G1_ARMS = [".*_shoulder_.*_joint", ".*_elbow_joint"]


def feet_air_time_biped_turning(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg):
    """Isaac Lab's feet_air_time_positive_biped, but also paid for turn-only commands.

    The original pays nothing unless a linear speed is commanded, so a G1 asked only to turn
    had no reason to step and learned to stand still (and twist its waist) instead.
    """
    import torch

    sensor = env.scene.sensors[sensor_cfg.name]
    air = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact > 0.0
    in_mode = torch.where(in_contact, contact, air)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.norm(cmd[:, :2], dim=1) > 0.1) | (torch.abs(cmd[:, 2]) > 0.2)
    return reward * moving


def biped_flight(env, command_name: str, sensor_cfg: SceneEntityCfg):
    """1 while both feet are off the ground and a move is commanded: walking, not hopping.

    Without it the G1 learned a fast skipping shuffle (both feet up 14% of the time, ~8
    touchdowns/s at 0.4 m/s) that tracked speed well in Isaac but toppled in Gazebo.
    """
    import torch

    sensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.norm(cmd[:, :2], dim=1) > 0.1) | (torch.abs(cmd[:, 2]) > 0.2)
    return (~contact.any(dim=1)).float() * moving


def swing_clearance(env, command_name: str, target: float, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    """Squared shortfall of a swinging foot's height above the other foot, below ``target`` m."""
    import torch

    sensor = env.scene.sensors[sensor_cfg.name]
    swing = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] <= 0.0
    z = env.scene[asset_cfg.name].data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    lift = z - z.min(dim=1, keepdim=True)[0]
    short = torch.clamp(target - lift, min=0.0) ** 2
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.norm(cmd[:, :2], dim=1) > 0.1) | (torch.abs(cmd[:, 2]) > 0.2)
    return torch.sum(short * swing, dim=1) * moving


@configclass
class G1Rewards(RewardsCfg):
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    # weight 2 as in Isaac Lab's G1 rough task; at 1 the G1 hardly learned to turn
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    # gait shaping (fine-tune "stride", isaac/README.md): longer steps, no flight, lift the feet
    feet_air_time = RewTerm(
        func=feet_air_time_biped_turning,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "threshold": 0.5,
        },
    )
    flight = RewTerm(
        func=biped_flight,
        weight=-2.0,
        params={"command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
    )
    swing_clearance = RewTerm(
        func=swing_clearance,
        weight=-50.0,
        params={"command_name": "base_velocity", "target": 0.08,
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link")},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_ARMS)}
    )
    joint_deviation_waist = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*_joint")},
    )


@configclass
class G1EnvCfg(_Base):
    robot_name = "g1"
    rewards: G1Rewards = G1Rewards()

    def __post_init__(self):
        super().__post_init__()
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 400
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 120
        self.scene.robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.setup_common("torso_link")
        self.events.base_com = None
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        # wrists are held at their default by PD; the policy drives the rest
        self.actions.joint_pos.joint_names = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint",
                                              "waist_.*_joint", *G1_ARMS]
        self.commands.base_velocity.vel_yaw_success_threshold = 0.8
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.3, 0.3)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        # Direct turn-rate commands for most envs, plus standing and frequent switches: under
        # heading control alone the G1 barely learned to turn on the spot, which the fleet
        # does before driving off. Fine-tuned from the first full run (isaac/README.md).
        self.commands.base_velocity.rel_heading_envs = 0.2
        self.commands.base_velocity.rel_standing_envs = 0.1
        self.commands.base_velocity.resampling_time_range = (4.0, 8.0)
        # rewards (Isaac Lab G1 flat settings)
        self.rewards.lin_vel_z_l2.weight = -0.2
        self.rewards.undesired_contacts = None
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.dof_acc_l2.weight = -1.0e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint"])
        self.rewards.dof_torques_l2.weight = -2.0e-6
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_.*", ".*_knee_joint"]
        )
        # End the episode when anything but a foot touches the ground. With only the torso and
        # pelvis here, the first G1 run learned to kneel and sit (pelvis ~0.24 m up) to survive.
        self.terminations.base_contact.params["sensor_cfg"].body_names = [
            "pelvis", "torso_link", ".*_hip_.*_link", ".*_knee_link", ".*_shoulder_.*_link", ".*_elbow_link"]
