# RoboMining — Project Plan

Source brief: [`RoboMining.pdf`](../RoboMining.pdf). This document turns the brief into an
actionable, trackable plan and records what has been built.

## 1. What the project is

A **multi-robot gold-mining simulation** used to develop and validate the software that
coordinates a heterogeneous robot fleet on a mine site, before any real hardware is deployed.

| Element | Decision from the brief |
|---|---|
| Mine type | **Open-pit gold mine** first (more tractable than underground); underground later |
| Design inputs | Pre-feasibility study parameters: 5 m benches, 10 m ramp, 30–45° overall slope, ROM pad ≈200 m from pit exit, heap-leach pad stacked 5 m |
| World scope | A representative "digital twin" of key functional zones (pit, ramp, haul road, ROM pad, crusher, conveyor, leach pad), not a full-fidelity mine |
| Processing | No chemistry (cyanide leach and electrowinning are out of scope). Focus on **material handling and inspection** |
| Fleet | Unitree **G1** (manipulation/sampling), Unitree **A2** (industrial inspection/patrol), Unitree **Go2** (light scout), **DJI Matrice 350 RTK** (aerial LiDAR survey), custom **skid-steer UGV** (haulage), optional **DJI FlyCart 30** (aerial heavy lift) |
| Middleware | **ROS 2**: one namespace per robot, a central **task allocator** sending goals to per-robot action servers |
| Simulator | **Recommended strategy: start with Gazebo**, use **PERSEPHONE-WORLDS** for underground, move to **Isaac Sim** only when photoreal synthetic data or presentation-grade rendering is needed |

### Recommended Strategy (from the brief)

1. **Build the open-pit mine terrain in Gazebo** with the bench and ramp parameters, integrate
   the robot models, and get the full chain working end to end: multi-robot communication,
   task allocation and simple collaboration. **← in progress (milestone M1 below)**
2. **Use PERSEPHONE-WORLDS** ready-made worlds for underground and confined-space scenarios.
3. **Re-evaluate Isaac Sim** for large-scale synthetic perception data or high-fidelity demos.
   Gazebo-validated task logic and ROS 2 interfaces are reused.

## 2. Environment

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 (noble) |
| ROS 2 | Jazzy |
| Simulator | Gazebo Harmonic (gz-sim 8.15), `ros_gz_bridge`, `ros_gz_sim` |
| GPU | NVIDIA RTX 5060 Laptop (GPU LiDAR and cameras via ogre2) |

## 3. Architecture (Gazebo phase)

```
mine_params.yaml ─┐                      ┌─> open_pit_mine.sdf ──> gz sim (Harmonic)
fleet.yaml ───────┼─> robomining_world ──┼─> meshes/open_pit_terrain.obj        │ gz topics /<robot>/...
                  │   (generator)        ├─> bridge.yaml ──> ros_gz_bridge <────┘
                  │                      ├─> site_map.yaml (waypoint graph)
                  │                      └─> fleet_resolved.yaml
mission.yaml ─────┴──────────────────────────────┐
                                                 v
             task_allocator ──ExecuteTask action──> /<robot>/robot_agent ──cmd_vel──> robot
                   ^                                        │
                   └───────────── /fleet/status <───────────┘  (odom in, heartbeat out)
                                  /fleet/tasks  (task state changes)
```

* **Simulator-agnostic core.** Geometry, site graph, routing, mission expansion, allocation
  and control laws are pure Python with no ROS or Gazebo imports. Porting to Isaac Sim means
  replacing the world exporter and robot models; the fleet code stays the same.
* **Topic contract.** Each robot provides `/<name>/cmd_vel`, `/<name>/odom` (world frame),
  `/<name>/imu` and its sensor topics. Any robot model that meets this contract can be dropped in.
* **Robot proxies.** Each robot has its real footprint, mass and sensor suite, but moves on a
  hidden differential-drive base with caster balls (ground) or a velocity-controlled body (air). The official Unitree URDFs are
  packaged (M3.1); they replace the stand-ins once a locomotion controller drives them.

## 4. Milestones

Status key: ✅ done · 🟡 in progress · ⬜ not started

### M1: Open-pit world + end-to-end fleet chain in Gazebo (Strategy item 1; brief Steps 1–2) 🟡 core done; polish items remain

| # | Deliverable | Status |
|---|---|---|
| 1.1 | Parametric open-pit generator: 5 m benches (2 in the demo, 10 m deep), 70° faces, berm derived from the 40° overall slope, 10 m spiral ramp (12.5 % grade in the demo) with a 45° fill shoulder on its inner side | ✅ |
| 1.2 | Site layout: haul road, ROM pad + stockpile, primary crusher + hopper, inclined conveyor, 5 m heap-leach pad + irrigation lines, staging area, gold-ore sample rocks. All sizes are parameters; the demo uses a compact plant (ROM pad 70 m from the pit exit, 40 m conveyor, 50×50 m pad) so the mission fits in ~10 min | ✅ |
| 1.3 | Named waypoint graph (`site_map.yaml`) with zone-aware edges (pit floor, ramp, surface, obstacle-checked) | ✅ |
| 1.4 | Robot proxies for G1, A2, Go2, M350, UGV (+ FlyCart 30) with LiDAR/camera/IMU; world-frame odometry. M350: RGB camera + 3D LiDAR on a 3-axis gimbal commanded from ROS 2 (`/<name>/gimbal/<axis>/cmd_pos`); `payload:=light` (default) renders it cheaply enough for the walking robots, `full` is the 1080p/250 m spec | ✅ |
| 1.5 | ROS 2 bridge generated per robot, one namespace per robot | ✅ |
| 1.6 | `robomining_interfaces`: `RobotStatus`, `TaskState`, `ExecuteTask` action | ✅ |
| 1.7 | Robot agent (waypoint follower + timed task actions + heartbeat) | ✅ |
| 1.8 | Task allocator: capability-, cost- and dependency-aware greedy assignment with retry | ✅ |
| 1.9 | Demo mission: survey + ROM patrol + plant inspection + sample→haul collaboration | ✅ |
| 1.9a | Fleet starts and finishes parked together: an 8-slot staging lot with per-slot approach lanes, generated `return_home` tasks, vertical drone take-off and landing | ✅ |
| 1.10 | Unit tests for geometry, generator, routing, missions, allocator and control | ✅ |
| 1.11 | Headless end-to-end mission run verified: **MISSION COMPLETE 8/8** (UGV ramp round-trips ≈330–475 s sim), clean Ctrl-C shutdown | ✅ |
| 1.12 | RViz config + fleet visualisation (robot poses, routes, task states) | ⬜ |
| 1.13 | Physical sample transfer (attach the ore rock to the G1 and UGV via `DetachableJoint`) | ⬜ |

**Exit criteria:** `ros2 launch robomining_bringup mine_sim.launch.py` runs the demo
mission to `MISSION COMPLETE` with every robot moving on real terrain.

### M2: Mining task logic (brief Step 3) ⬜

* Ore sampling: G1 picks a rock and places it in a sample bag or the UGV bed (manipulation, not a timed dwell).
* Haulage: loaded-mass effects on the UGV; ROM dump and stockpile growth.
* Inspection: perception checks on the conveyor and leach pad (e.g. a camera-based anomaly flag).
* Allocation using robot availability, location and battery; recharge tasks.
* Mission monitor/dashboard node (`/fleet/tasks` → summary, timing KPIs).

### M3: Real robot models and controllers ⬜

| # | Item | Status |
|---|------|--------|
| 3.1 | Import the official Unitree `go2/a2/g1` descriptions from unitree_ros (pinned commit) as ROS 2 `ament_cmake` packages; `gz_ros2_control` with effort interfaces, JTC (PD) + inactive effort controller, IMU, stand pose; `unitree_gz.launch.py` | ✅ all three stand and follow trajectories in Gazebo (G1 on the fixed rig) |
| 3.2 | Locomotion: RL velocity policies trained in Isaac Lab (`isaac/`), exported to numpy and run by `unitree_locomotion`'s `policy` node on `cmd_vel` (the model-based trot / ZMP walkers remain as `gait:=model`) | ✅ Go2 and A2 to 1 m/s in all directions, G1 to 0.6 m/s with turns on the spot and side-steps; no falls in repeated Gazebo test sequences |
| 3.3 | Swap the stand-ins in the mine for the real models once they walk; keep the topic contract (`/<name>/cmd_vel`, `/<name>/odom`) | ✅ `legged:=true` (default): the Go2, A2 and G1 walk the mine on their policies, spawned on a release gantry; ramp traffic keeps right and keeps its distance. Demo mission shortened to fit ~10 min sim (10 m pit, compact plant, one sample and haul): **MISSION COMPLETE, 12/12 tasks** (~530 s sim, ~16 min wall on the laptop: the sim slows to 0.3–0.6× while the G1 is on the ramp), drone following the G1 1 m behind and 1 m above; worst tilt G1 10.5°, A2 5.5°, Go2 17° |
| 3.4 | Mining excavator and articulated haul truck from the `artifacts/` URDFs: `mining_{excavator,hauler}_description` (fixed xacro namespace and hardware plugin name, one YAML map per controller node, friction through `<gazebo reference>`, world-frame odometry, payload-sized LiDAR, detachable ore load), `mining_machines` drivers (tracks / articulated steering from `cmd_vel`, IK dig and truck-loading cycles, bed tipping), dig area on the pit floor, `excavate` task and straight truck run-in / run-out | ✅ Full demo mission with the whole fleet: **MISSION COMPLETE, 17/17 tasks** (~545 s sim, ~20 min wall): truck spotted in 79 s, loaded in two passes in 44 s, hauled and tipped on the ROM pad in 134 s; machines start before the walking robots and the mission waits for every robot's controllers, since a controller switch stalls the sim and tipped the G1/Go2 over at start-up |
* PX4/ArduPilot SITL or a multicopter motor model for the M350 / FlyCart.
* Nav2 per robot (costmaps from LiDAR) to replace straight-line waypoint following.
* Validate the 45° slope and grasping limits conservatively (sim-to-real gap, per the brief).

### M4: Underground with PERSEPHONE-WORLDS (Strategy item 2; brief Step 4) ⬜

* Load PERSEPHONE-WORLDS underground and confined-space worlds and generate a site graph for them.
* Reuse the allocator and agents unchanged; tighten speeds and tolerances for drifts.

### M5: Isaac Sim (Strategy item 3), only if needed ⬜

Triggers: large-scale synthetic data for perception training, or photoreal demos.
Export the same heightfield and layout to USD, re-create the robot topic contract through the
Isaac ROS 2 bridge, and reuse `robomining_fleet` as is.

## M6: Implemnt Unitree RobotSkills is an out-of-the-box framework that connects real R1-D, G1-D and R1-7a robots to frontier AI models. https://github.com/unitreerobotics/unitree_robotskills repository at https://github.com/unitreerobotics/

## 5. Risks and gaps (from the brief)

* **No standard mining schematic.** Mitigated: the world is generated from documented parameters (`mine_params.yaml`), so it can be tuned as better data arrives.
* **Gold processing is complex.** Out of scope; only robotics-relevant material flow points are modelled.
* **Sim-to-real gap.** Proxy locomotion is optimistic; M3 adds real dynamics, and slope and grasp limits must be validated conservatively.
* **Ramp edges.** The first end-to-end run showed the UGV wedging against a sheer ramp edge. Fixed with a 30° fill shoulder and 6 m ramp waypoints; real Nav2 costmaps (M3) will remove the dependence on dense waypoints.
* **Spiral ramp limit.** The generator rejects pits whose ramp needs more than one revolution. Deeper pits need switchbacks (future work).
