"""Play a checkpoint in Isaac Lab on flat ground with a fixed command (forward speed, turn rate) and report
resets, base height and speed. Also checks that the exported numpy policy (policies/<robot>.npz,
from export_policy.py) gives the same actions as the torch network.

    cd isaac && PYTHONPATH=. uv run --project ~/IsaacLab python eval_policy.py g1 <run>/model_N.pt [vx] [wz]

A healthy G1 stands with its pelvis ~0.75 m up; a policy that learned to kneel shows ~0.25 m.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

robot, ckpt = sys.argv[1], sys.argv[2]
vx = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
wz = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
sys.argv = sys.argv[:1]

import robomining_rl
robomining_rl.register()

from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import resolve_task_config
import argparse

task = f"RoboMining-Velocity-{robot.capitalize()}"
env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=False)
env_cfg.scene.num_envs = 16
env_cfg.scene.terrain.terrain_type = "plane"
env_cfg.scene.terrain.terrain_generator = None
env_cfg.curriculum.terrain_levels = None
env_cfg.events.push_robot = None
c = env_cfg.commands.base_velocity
c.ranges.lin_vel_x = (vx, vx); c.ranges.lin_vel_y = (0.0, 0.0); c.ranges.ang_vel_z = (wz, wz)
c.heading_command = False; c.rel_standing_envs = 0.0
args = argparse.Namespace(headless=True, device="cuda:0", num_envs=16, task=task)
with launch_simulation(env_cfg, args):
    import gymnasium as gym, torch, numpy as np
    sys.path.insert(0, os.path.join(REPO, "src/unitree/unitree_locomotion"))
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl import create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg, check_rsl_rl_version
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env = gym.make(task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    from unitree_locomotion.policy import Policy
    npol = Policy(os.path.join(REPO, f"src/unitree/unitree_locomotion/policies/{robot}.npz"))
    obs = env.get_observations()
    robot_a = env.unwrapped.scene["robot"]
    resets = 0; zs = []; vs = []; ws = []; maxdiff = 0.0
    # gait: foot contacts (biped: ankle_roll links, quadruped: calves)
    sensor = env.unwrapped.scene["contact_forces"]
    feet, _ = sensor.find_bodies(".*_ankle_roll_link" if robot == "g1" else ".*_calf")
    contacts = []
    for i in range(500):
        with torch.no_grad():
            act = policy(obs)
        o = obs["policy"] if hasattr(obs, "keys") else obs
        o0 = o[0].cpu().numpy()
        a_np = npol.forward(o0)
        maxdiff = max(maxdiff, float(np.abs(a_np - act[0].cpu().numpy()).max()))
        obs, _, dones, _ = env.step(act)
        resets += int(dones.sum())
        contacts.append((sensor.data.net_forces_w[:, feet, 2] > 1.0).cpu().numpy())
        zs.append(robot_a.data.root_pos_w[:, 2].mean().item())
        vs.append(robot_a.data.root_lin_vel_b[:, 0].mean().item())
        ws.append(robot_a.data.root_ang_vel_b[:, 2].mean().item())
    print(f"RESULT robot={robot} vx={vx} resets={resets} (16 envs) z_mean={np.mean(zs):.3f} z_min={np.min(zs):.3f} "
          f"vx_mean={np.mean(vs[100:]):+.2f} wz={wz} wz_mean={np.mean(ws[100:]):+.2f} numpy_vs_torch_maxdiff={maxdiff:.2e}", flush=True)
    c = np.array(contacts[100:])  # (steps, envs, feet)
    n_down = c.sum(-1)
    dt = env.unwrapped.step_dt
    touchdowns = (np.diff(c.astype(int), axis=0) == 1).sum() / c.shape[1] / (len(c) * dt)
    print(f"GAIT flight(all feet up)={np.mean(n_down == 0) * 100:.0f}% all_down={np.mean(n_down == c.shape[2]) * 100:.0f}% "
          f"touchdowns_per_s={touchdowns:.1f} (all feet together)", flush=True)
    if c.shape[2] == 2:
        both_switch = np.mean((np.diff(c[:, :, 0].astype(int), axis=0) != 0) & (np.diff(c[:, :, 1].astype(int), axis=0) != 0))
        print(f"GAIT biped: left={c[:, :, 0].mean() * 100:.0f}% right={c[:, :, 1].mean() * 100:.0f}% down, "
              f"feet switching in the same step={both_switch * 100:.1f}% of steps", flush=True)
    env.close()
