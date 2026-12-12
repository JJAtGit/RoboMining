# Isaac Lab locomotion training

Trains the walking policies the mine runs for the Unitree Go2, A2 and G1. The robots
are the same URDFs Gazebo uses, and the PD gains are ones Gazebo's controllers can
reproduce, so a trained policy transfers sim-to-sim without changes.

Needs a local Isaac Lab (`~/IsaacLab`, uv environment) and Isaac Sim (`~/isaacsim`, only
for the URDF to USD conversion). Override the paths with `ISAACLAB=...`.

## Steps

```bash
# 1. URDFs: expand the xacros (keeps the G1 flat soles), drop Gazebo tags  -> assets/<robot>/
source /opt/ros/jazzy/setup.bash && source install/setup.bash
python3 isaac/export_training_urdf.py

# 2. USD: Isaac Sim's URDF importer (merged fixed joints, no drive gains)   -> assets/<robot>/usd/
~/isaacsim/python.sh isaac/convert_usd.py

# 3. Train (headless, 4096 envs). Logs: isaac/logs/rsl_rl/robomining_<robot>/<date>/
isaac/train.sh go2          # 1500 iterations, ~1 h on an RTX 5060 laptop GPU
isaac/train.sh a2           # 1500 iterations, ~1 h
isaac/train.sh g1           # 3000 iterations, ~3 h (the shipped policy: see "G1 turning" and "G1 stride" below)

# 4. Export the newest checkpoint for ROS (numpy weights + I/O layout) and write the
#    matching controller gains:
#      src/unitree/unitree_locomotion/policies/<robot>.npz
#      src/unitree/<robot>_description/config/<robot>_policy_controllers.yaml
~/IsaacLab/.venv/bin/python isaac/export_policy.py go2

# 5. Optional sanity check in Isaac: 16 robots, flat ground, fixed command. Prints resets,
#    base height and speed, and checks the numpy export against the torch network.
(cd isaac && PYTHONPATH=. uv run --project ~/IsaacLab python eval_policy.py go2 logs/rsl_rl/robomining_go2/<run>/model_1499.pt 0.5)

# 6. Rebuild and run
colcon build --symlink-install --packages-select unitree_locomotion go2_description
ros2 launch robomining_bringup unitree_gz.launch.py robot:=go2            # gait:=policy
ros2 launch robomining_bringup mine_sim.launch.py                         # legged:=true
```

Watch training with `tensorboard --logdir isaac/logs/rsl_rl`.

## Tasks (`robomining_rl/`)

`RoboMining-Velocity-{Go2,A2,G1}`, registered via `--external_callback robomining_rl.register`.
They build on Isaac Lab's `core/velocity` task, with these changes:

| | |
|---|---|
| Observation | base linear / angular velocity, projected gravity, command (vx, vy, wz), joint positions and velocities, last action. Blind: no height scan. In Gazebo the base velocity comes from `OdometryPublisher` (ground truth); a real robot would need a state estimator. |
| Action | joint position offsets × scale (Go2/A2 0.25, G1 0.5) at 50 Hz; the G1 wrists are held still |
| Terrain | flat, small bumps (≤ 4 cm), slopes up to 0.25 (14°), with a curriculum. The mine's haul road has a 10 % grade. |
| Randomisation | friction 0.5–1.25, base mass ±25 %, CoM shift, pushes |
| Commands | Go2/A2: vx ±1, vy ±0.6, wz ±1. G1: vx −0.5…1, vy ±0.3, wz ±1 |
| Termination | Go2/A2: base contact. G1: contact on anything but the feet. With only the torso and pelvis, the first G1 run learned to kneel to survive. |
| G1 turning | Turn tracking weighted 2 (as in Isaac Lab's G1 rough task); the stepping reward also pays for turn-only commands (`feet_air_time_biped_turning`); direct turn-rate commands for 80 % of envs, 10 % standing, commands resampled every 4–8 s. Without these the G1 turned at 0.05 rad/s when asked for 0.6. The shipped G1 had 1400 iterations without them, 100 with the new commands only, then 1000 with all three (`--checkpoint …/model_1500.pt --max_iterations 1000 --run_name turn2`, `model_2499.pt`). |
| G1 stride | That G1 tracked well but hopped: both feet off the ground 14 % of the time, ~8 touchdowns/s at 0.4 m/s, and it fell over in a real-time Gazebo run. Fine-tuned 800 iterations with a flight penalty (`biped_flight`, −2), a swing-foot clearance penalty below 8 cm (`swing_clearance`, −50) and the stepping reward at 0.5 s / weight 1 (`--checkpoint …turn2/model_2499.pt --max_iterations 800 --run_name stride`, final `model_3298.pt`, the shipped G1). Now 0 % flight, ~5 touchdowns/s, legs alternating; backward walking weakened to about half the commanded speed. `eval_policy.py` prints these gait numbers. |
| A2 fine-tune | 600 more iterations from the first run, with more turn-on-the-spot and standing commands, shorter command intervals and friction down to 0.4. The first run fell when turning on the spot in Gazebo. `./train.sh a2 --checkpoint <run>/model_1499.pt --max_iterations 600 --run_name turn` |

### PD gains

Gazebo runs the joint PD explicitly, once per physics step (2 ms in the mine, 1 ms in
the single-robot test world), with no rotor armature. For a joint with reflected
inertia *I* and step *dt*:

* kd < I/dt
* kp < I/dt²

`src/unitree/joint_inertia.py` lists the bounds. The tightest are the G1 ankle roll and
wrist roll: I ≈ 3.8e-4 kg·m², so kd < 0.19 at 2 ms. The training gains stay inside these
bounds:

| Robot | Gains (kp / kd) |
|---|---|
| Go2 | 25 / 0.5 |
| A2 | 80 / 2 |
| G1 legs | hips 100 / 2.5, knees 150 / 4 |
| G1 ankles | pitch 40 / 1, roll 30 / 0.1 |
| G1 upper body | waist 200 / 5, arms 40 / 1, wrists 10 / 0.1 |

Isaac Lab's own Unitree configs add rotor armature, which Gazebo's SDF cannot express.
These do not, so both simulators see the same joint dynamics.
