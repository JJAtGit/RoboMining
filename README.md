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
docs/
  PROJECT_PLAN.md          understanding of the brief, architecture, milestones
```

## Prerequisites

* Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic (`gz-harmonic`)
* `ros-jazzy-ros-gz-bridge`, `ros-jazzy-ros-gz-sim`
* `python3-numpy`, `python3-yaml`

## Build

```bash
cd ~/Projects/RoboMining
```

```bash
source /opt/ros/jazzy/setup.bash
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

```bash
ros2 topic echo /fleet/tasks
```

```bash
ros2 topic echo /fleet/status --field state
```

```bash
ros2 topic pub --once /go2_scout/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 1.0}}"
```

Every robot uses its name as its ROS namespace: `/<robot>/cmd_vel`, `/<robot>/odom` (world
frame), `/<robot>/imu`, `/<robot>/lidar` (+ `/points`), `/<robot>/camera/image` and
`/<robot>/execute_task` (action).

## Demo mission

[`mission_demo.yaml`](src/robomining_bringup/config/mission_demo.yaml), from brief Phase 3
Steps 2–3:

1. **survey_pit**: the M350 flies a lawn-mower pattern over the pit at 35 m.
2. **patrol_rom_pad**: two loops of the ROM pad corners (A2 or Go2).
3. **inspect_plant**: crusher feed, conveyor and leach pad with a dwell at each point.
4. **sample_1 / sample_2**: the G1 walks to an ore sample, collects it and places it at the pit-floor drop zone.
5. **haul_1 / haul_2**: each depends on its sample. The UGV drives down the ramp, loads, climbs back out and dumps on the ROM pad.

The allocator assigns each ready task to the idle robot with the right capability and the
shortest route. Dependencies, priorities and one retry are handled automatically.

## Tests

```bash
python3 -m pytest src/robomining_world/test src/robomining_fleet/test
```

## Design notes

* **Robot proxies.** Each robot has its real footprint, mass and sensors, but moves on a hidden
  skid-steer base (ground) or a velocity-controlled body (air). Real Unitree/DJI models and
  controllers come in milestone M3. Any model that provides the same topics works with the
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
