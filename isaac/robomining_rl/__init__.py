"""Isaac Lab locomotion tasks for the RoboMining Unitree robots (Go2, A2, G1).

The robots are the same URDFs Gazebo runs (exported by ../export_training_urdf.py and
converted by ../convert_usd.py), with joint PD gains that the Gazebo controllers can
reproduce, so a policy trained here runs unchanged in the mine.

Register with Isaac Lab's trainer through ``--external_callback robomining_rl.register``
(see ../train.sh).
"""
import sys

import gymnasium as gym

ROBOTS = ("go2", "a2", "g1")


def register() -> list[str]:
    """Register ``RoboMining-Velocity-<Robot>`` tasks; returns argv for Isaac Lab's Hydra filter."""
    for robot in ROBOTS:
        name = f"RoboMining-Velocity-{robot.capitalize()}"
        if name in gym.registry:
            continue
        gym.register(
            id=name,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"robomining_rl.env_cfg:{robot.capitalize()}EnvCfg",
                "rsl_rl_cfg_entry_point": f"robomining_rl.agents:{robot.capitalize()}PPORunnerCfg",
                "default_agent": "rsl_rl",
            },
        )
    return sys.argv[1:]
