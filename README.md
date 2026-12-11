# RoboMining

Multi-robot **gold-mining simulation** built on ROS 2 Jazzy and Gazebo Harmonic. A
heterogeneous fleet works together on a procedurally generated open-pit gold mine:

* Unitree **G1** humanoid: ore sampling
* Unitree **A2** and **Go2** quadrupeds: patrol and inspection
* **DJI Matrice 350 RTK** drone: aerial survey
* Haulage **UGV**: sample transport

The project brief is [`RoboMining.pdf`](RoboMining.pdf). The full plan and milestone status
are in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

> **Strategy:** start with Gazebo and keep the door open for Isaac Sim. All coordination
> logic is simulator-agnostic Python behind a ROS 2 topic and action contract.

## Status

**Milestone M1 (Strategy item 1): open-pit world + end-to-end fleet chain in Gazebo.**
The world generator, robot proxies, ROS bridge, robot agents, task allocator and demo mission
are implemented. The demo mission runs headless to `MISSION COMPLETE: 8/8 tasks succeeded`,
and all unit tests pass. Next up: RViz fleet visualisation and physical sample transfer (see the plan).

## The mine

Generated from [`mine_params.yaml`](src/robomining_world/config/mine_params.yaml), which uses
the pre-feasibility parameters from the brief:

| Feature | Value |
|---|---|
| Benches | 4 × 5 m (20 m deep), 70° faces, 4.1 m berms (derived from the overall slope) |
| Overall pit slope | 40° (design range 30–45°) |
| Haul ramp | 10 m wide, 10 % grade, ~200 m spiral from rim to floor, 30° fill shoulder on the inner side |
| Pit | 30 m floor radius, 53.8 m rim radius |
| ROM pad | 60 × 40 m, 200 m from the pit exit, with stockpile |
| Plant | Primary crusher + hopper, 80 m inclined conveyor, 80 × 80 × 5 m heap-leach pad with irrigation lines |
| Ore samples | Gold-coloured rocks with orange marker poles on the pit floor |

## Workspace layout

```
src/
  robomining_interfaces/   RobotStatus.msg, TaskState.msg, ExecuteTask.action
  robomining_world/        procedural mine generator -> SDF world, terrain mesh, site graph, bridge config
  robomining_fleet/        task_allocator + robot_agent nodes; routing / mission / allocation / control (pure Python)
  robomining_bringup/      mine_sim.launch.py, fleet.yaml, mission_demo.yaml
  unitree/                 official Unitree Go2 / A2 / G1 models adapted for ROS 2 + gz_ros2_control
    import_unitree_assets.py   fetches the upstream URDFs + meshes (pinned commit)
    {go2,a2,g1}_description/   ament_cmake packages: xacro wrapper, ros2_control, controllers
docs/
  PROJECT_PLAN.md          understanding of the brief, architecture, milestones
```

## Prerequisites

* Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic (`gz-harmonic`)
* `ros-jazzy-ros-gz-bridge`, `ros-jazzy-ros-gz-sim`
* `python3-numpy`, `python3-yaml`
* For the Unitree models: `ros-jazzy-gz-ros2-control`, `ros-jazzy-ros2-controllers`
  (and optionally `ros-jazzy-ros2controlcli` for the `ros2 control` command)

## Build

```bash
cd ~/Projects/RoboMining
```

```bash
source /opt/ros/jazzy/setup.bash
```

Import the official Unitree models once after cloning. They are fetched from GitHub,
not committed:

```bash
python3 src/unitree/import_unitree_assets.py
```

```bash
colcon build --symlink-install
```

```bash
source install/setup.bash
```

## Run

Full simulation with the Gazebo GUI and the demo mission:

```bash
ros2 launch robomining_bringup mine_sim.launch.py
```

Headless:

```bash
ros2 launch robomining_bringup mine_sim.launch.py gui:=false
```

World and robots only, so you can drive the robots yourself:

```bash
ros2 launch robomining_bringup mine_sim.launch.py run_mission:=false
```

Launch arguments: `gui`, `run_mission`, `mine_params`, `fleet`, `mission`, `world_name` and
`out_dir`. Generated files go to `~/.cache/robomining/open_pit` by default.

Generate the world without launching:

```bash
ros2 run robomining_world generate_world --mine-params src/robomining_world/config/mine_params.yaml --fleet src/robomining_bringup/config/fleet.yaml
```

### Watching the fleet

Every new terminal must source the workspace first. Otherwise `ros2 topic echo` reports
"The message type 'robomining_interfaces/msg/TaskState' is invalid":

```bash
source ~/Projects/RoboMining/install/setup.bash
```

`/fleet/tasks` prints only when a task changes state. `/fleet/status` is a 1 Hz heartbeat
from every robot.

```bash
ros2 topic echo /fleet/tasks
```

```bash
ros2 topic echo /fleet/status --field state
```

To drive a robot by hand, launch with `run_mission:=false`. During a mission its agent sends
`cmd_vel` at 20 Hz and overrides you. Publish at a steady rate, not `--once`:

```bash
ros2 topic pub -r 10 /go2_scout/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 1.0}}"
```

Every robot uses its name as its ROS namespace: `/<robot>/cmd_vel`, `/<robot>/odom` (world
frame), `/<robot>/imu`, `/<robot>/lidar` (+ `/points`), `/<robot>/camera/image` and
`/<robot>/execute_task` (action).

### Official Unitree models (Go2, A2, G1)

The `src/unitree/` packages wrap the official models from
[unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) (BSD-3-Clause)
for ROS 2 Jazzy and Gazebo Harmonic. Unitree ships them as ROS 1 or plain assets. The
import script rewrites their mesh paths to `package://`, strips the Gazebo Classic plugins,
and pins the upstream commit. Each `<robot>.urdf.xacro` then adds the ROS 2 parts:

* a `<ros2_control>` block with an effort command interface on every joint (limits from upstream);
* the `gz_ros2_control` plugin, with controllers in `config/<robot>_controllers.yaml`;
* an IMU on the base link;
* a standing pose (`config/<robot>_stand_pose.yaml`) used as the initial joint positions.

Spawn one robot on a flat test world:

```bash
ros2 launch robomining_bringup unitree_gz.launch.py robot:=go2
```

`robot:=a2` and `robot:=g1` work the same way. Add `fixed:=true` to bolt the base to the world
as a test rig (no walking).

`joint_trajectory_controller` holds the stand pose with PD torque control. Measured in a
headless run (before the walking gains below):

| Robot | Base height standing | Joint error holding the pose | Trajectory (crouch / knees + arms) |
|---|---|---|---|
| Go2 | 0.31 m (FK 0.32 m) | max 4.5°, mean 1.8° | completes; base drops to 0.22 m |
| A2 | 0.40 m (FK 0.42 m) | max 3.6°, mean 1.3° | completes; base drops to 0.29 m |
| G1 (`fixed:=true`) | on the rig | max 1.7°, mean 0.3° | completes |

To move the joints:

```bash
ros2 action send_goal /joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [FL_thigh_joint, FR_thigh_joint], points: [{positions: [1.2, 1.2], time_from_start: {sec: 1}}]}}"
```

### Walking

The launch file starts a walking controller (`src/unitree/unitree_locomotion`, `walk:=true`
by default). Drive the robot with `geometry_msgs/Twist` on `cmd_vel`:

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}, angular: {z: 0.3}}"
```

It is model-based (numpy only) and streams joint set-points to `joint_trajectory_controller`:

* **Go2, A2**: trot with Raibert foot placement, leg odometry with a speed integral, and
  IMU levelling.
* **G1**: ZMP preview control (Kajita) on a linear inverted pendulum, an online footstep
  planner, 6-DoF leg IK, load compensation (pre-bends each stance joint by τ/kp), and
  feedback from the CoM measured through the IMU and joint encoders.

Measured in headless Gazebo runs:

| Robot | Forward | Other | Notes |
|---|---|---|---|
| Go2 | 0.42 m/s at 0.4, 0.80 at 0.8 | back 0.3, sideways 0.3, arcs, turns 0.6 rad/s | 30 s mixed sequence, no falls |
| A2 | 0.41 m/s at 0.4, 0.83 at 0.8 | back, sideways, arcs, turns | 30 s mixed sequence, no falls |
| G1 | 0.15 and 0.19 m/s (capped at 0.2) | turns ≤ 0.4 rad/s, arcs, backward 0.1 | 30 s straight walks: 3/3 at 0.15 m/s, 3/3 at 0.2 m/s |

The G1 has limits. It is slow, and it does not side-step (`max_vy` is 0); sideways steps
still made it fall. Long mixed sequences can occasionally topple it. Every gait parameter is
a ROS parameter (`gait.<name>`; see `TrotParams` / `BipedParams`).

**In the mine**, the Go2, A2 and G1 wear these official meshes. They are posed standing
at their real height on top of the hidden wheeled bases that drive the mission
(`robomining_world/unitree_skin.py`). The walking controller runs on the standalone models
above; swapping it into the mine for the wheeled bases is the next step. If the models have not been imported, the robots
fall back to box visuals.

## Demo mission

[`mission_demo.yaml`](src/robomining_bringup/config/mission_demo.yaml), from brief Phase 3
Steps 2–3.

**Start and finish together.** The whole fleet starts parked in the staging-area lot, in
slots 6 m apart, and ends parked there again. The lot has two rows of four slots, and each
slot is entered by its own approach lane. Through-traffic is routed around the lot, so
moving robots never pass between parked ones. Slots are set in
[`fleet.yaml`](src/robomining_bringup/config/fleet.yaml), or assigned in order when left out.

1. **survey_pit**: the M350 flies a lawn-mower pattern over the pit at 35 m.
2. **patrol_rom_pad**: two loops of the ROM pad corners (A2 or Go2).
3. **inspect_plant**: crusher feed, conveyor and leach pad with a dwell at each point.
4. **sample_1 / sample_2**: the G1 walks to an ore sample, collects it and places it at the pit-floor drop zone.
5. **haul_1 / haul_2**: each depends on its sample. The UGV drives down the ramp, loads, climbs back out and dumps on the ROM pad.

The allocator assigns each ready task to the idle robot with the right capability and the
shortest route. Dependencies, priorities and one retry are handled automatically.

6. **return_home_<robot>** (generated by `finish: {return_home: true}`): each robot drives
   back to its own slot once no remaining task could still need it. The drone climbs
   vertically before leaving the lot, flies over at cruise altitude and descends vertically
   onto its slot. Robots that finish early go home early, so arrivals are staggered. The
   mission is complete only when the whole fleet is parked together again.

## Tests

```bash
python3 -m pytest src/robomining_world/test src/robomining_fleet/test src/unitree/test src/unitree/unitree_locomotion/test
```

## Design notes

* **Robot proxies.** Each robot has its real footprint, mass and sensors, but moves on a hidden
  differential-drive base with caster balls (ground), which pivots cleanly on the spot, or a
  velocity-controlled body (air). The Go2, A2 and G1 stand-ins
  are drawn with the official Unitree meshes (see above); the real articulated models
  replace them once a locomotion controller drives them (milestone M3). Any model that provides the same topics works with the
  fleet code unchanged.
* **Isaac Sim path.** Geometry, site graph, routing, allocation and control have no ROS or
  Gazebo dependencies, so only the world exporter and robot models need porting.

## Troubleshooting

* **`gz sim` says "I cannot find any available 'gz' command".** ROS Jazzy ships a vendored
  `gz` (`/opt/ros/jazzy/opt/gz_tools_vendor/bin/gz`) that is first in `PATH` after sourcing ROS
  and only knows `log`, `msg` and `param`. Point it at the system Gazebo Harmonic install:
  ```bash
  export GZ_CONFIG_PATH=/usr/share/gz
  ```
  The launch file sets this for you. Put the line in `~/.bashrc` for manual `gz` commands.
* **`symbol lookup error: /snap/core20/.../libpthread.so.0: undefined symbol: __libc_pthread_init`.**
  You're in a terminal started by a snap app, usually the **VS Code snap's integrated
  terminal**. It exports `GTK_PATH` and similar variables that make GUI programs load snap's
  libraries. `mine_sim.launch.py` strips these for Gazebo, and it runs the Gazebo server and GUI
  as separate processes, so a GUI crash no longer stops the simulation. For other GUI tools
  (`gz sim -g`, RViz) launched by hand from such a terminal, run
  ```bash
  unset GTK_PATH GIO_MODULE_DIR GTK_EXE_PREFIX GTK_IM_MODULE_FILE LOCPATH GSETTINGS_SCHEMA_DIR
  ```
  or use a normal system terminal.
* **The Gazebo GUI was closed.** The simulation and mission keep running. Reopen the GUI with
  `gz sim -g`, using the same `GZ_PARTITION` if you set one.
* **`libEGL warning: egl: failed to create dri2 screen`.** Harmless on NVIDIA laptops: Mesa
  probes first, then the NVIDIA EGL driver is used.
* **Two simulations interfering.** Isolate a run with its own `GZ_PARTITION` and
  `ROS_DOMAIN_ID`, for example
  ```bash
  GZ_PARTITION=mine2 ROS_DOMAIN_ID=42 ros2 launch robomining_bringup mine_sim.launch.py
  ```
* **colcon builds against the wrong Python.** Deactivate conda (`conda deactivate`) before
  building so `/usr/bin/python3` is used.
* **The SDF validator warns about `gz_frame_id`.** It's a Gazebo-specific sensor extension and
  the warning is harmless.
