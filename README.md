# RoboMining

Multi-robot **gold-mining simulation** built on ROS 2 Jazzy and Gazebo Harmonic. A
heterogeneous fleet works together on a procedurally generated open-pit gold mine:

* Unitree **G1** humanoid: ore sampling
* Unitree **A2** and **Go2** quadrupeds: patrol and inspection
* **DJI Matrice 350 RTK** drone: aerial survey
* Haulage **UGV**: sample transport
* Mining **excavator** and articulated **haul truck**: ore production (dig, load, haul, tip)

The project brief is [`RoboMining.pdf`](RoboMining.pdf). The full plan and milestone status
are in [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

> **Strategy:** start with Gazebo and keep the door open for Isaac Sim. All coordination
> logic is simulator-agnostic Python behind a ROS 2 topic and action contract.

## Status

**Milestone M1 (Strategy item 1): open-pit world + end-to-end fleet chain in Gazebo.**
The world generator, robot proxies, ROS bridge, robot agents, task allocator and demo mission
are implemented. The demo mission runs headless to `MISSION COMPLETE: 17/17 tasks succeeded`,
and all unit tests pass. Next up: RViz fleet visualisation and physical sample transfer (see the plan).

## The mine

Generated from [`mine_params.yaml`](src/robomining_world/config/mine_params.yaml), which uses
the pre-feasibility parameters from the brief. The pit and plant are scaled down so
the demo mission finishes in about 10 minutes:

| Feature | Value |
|---|---|
| Benches | 2 × 5 m (10 m deep), 70° faces, 4.1 m berms (derived from the overall slope) |
| Overall pit slope | 40° (design range 30–45°) |
| Haul ramp | 10 m wide, 12.5 % grade, 80 m spiral from rim to floor, 45° fill shoulder on the inner side |
| Pit | 20 m floor radius, 31.9 m rim radius |
| ROM pad | 40 × 30 m, 70 m from the pit exit, with stockpile |
| Plant | Primary crusher + hopper, 40 m inclined conveyor, 50 × 50 × 5 m heap-leach pad with irrigation lines |
| Ore samples | Gold-coloured rocks with orange marker poles on the pit floor |
| Dig area | Excavator dig face and blasted-ore muckpile on the pit floor, with a straight truck lane past it |

## Workspace layout

```
src/
  robomining_interfaces/   RobotStatus.msg, TaskState.msg, ExecuteTask.action
  robomining_world/        procedural mine generator -> SDF world, terrain mesh, site graph, bridge config
  robomining_fleet/        task_allocator + robot_agent nodes; routing / mission / allocation / control (pure Python)
  robomining_bringup/      mine_sim.launch.py, fleet.yaml, mission_demo.yaml
  robomining_vlm/          Gemini vision-language node: detect, point, spatial reasoning, task orchestration
ui/                        NiceGUI fleet test UI (fleet_test_ui.py) and its direct REST clients
  machines/                excavator and articulated hauler (from the artifacts/ URDFs)
    mining_excavator_description/  URDF + ros2_control config: tracks, 360° swing, boom/stick/bucket
    mining_hauler_description/     URDF + ros2_control config: centre-pivot steering, dump bed
    mining_machines/               drivers: cmd_vel -> controllers, dig/load cycles, bed tipping
  unitree/                 official Unitree Go2 / A2 / G1 models adapted for ROS 2 + gz_ros2_control
    import_unitree_assets.py   fetches the upstream URDFs + meshes (pinned commit)
    {go2,a2,g1}_description/   ament_cmake packages: xacro wrapper, ros2_control, controllers
    unitree_locomotion/        walking: RL policy node (policies/*.npz) and model-based gaits
isaac/                     Isaac Lab training of the walking policies (Go2, A2, G1)
docs/
  PROJECT_PLAN.md          understanding of the brief, architecture, milestones
```

## Prerequisites

* Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic (`gz-harmonic`)
* `ros-jazzy-ros-gz-bridge`, `ros-jazzy-ros-gz-sim`
* `python3-numpy`, `python3-yaml`
* For the Unitree models: `ros-jazzy-gz-ros2-control`, `ros-jazzy-ros2-controllers`
  (and optionally `ros-jazzy-ros2controlcli` for the `ros2 control` command)
* For the Gemini VLM: `ros-jazzy-cv-bridge`, `ros-jazzy-vision-msgs`, `python3-opencv` and the
  official SDK, which has no apt package: `pip install --user --break-system-packages google-genai`
* For the test UI: `pip install --user --break-system-packages nicegui httpx`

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

Launch arguments: `gui`, `run_mission`, `mine_params`, `fleet`, `mission`, `world_name`,
`out_dir`, `legged` (walking Unitree models, default `true`) and `gait` (`policy` or `model`).
Generated files go to `~/.cache/robomining/open_pit` by default.

**One sim at a time.** Stop the sim with Ctrl-C in its terminal. Closing the terminal tab
instead can leave its Gazebo server running. The next launch's robots then spawn into both
worlds and the walking robots fall over. So the launch refuses to start, and names the process,
while another Gazebo server shares its `GZ_PARTITION` or `ROS_DOMAIN_ID`. Stop that process
(`kill <pid>`), or run a second sim on its own partition and domain. `allow_other_sims:=true`
skips the check.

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

### M350 gimbal payload

The M350 carries a Zenmuse L2/H20T-style payload: an RGB camera (70° field of view) and a 3D
LiDAR (70°×75°) side by side on a 3-axis gimbal under the nose. The
gimbal is a yaw → roll → pitch joint chain, with one Gazebo `JointPositionController` per
axis. It starts pointing straight down (nadir) for surveying. Point it from ROS 2 in radians,
relative to the drone body:

```bash
ros2 topic pub --once /m350_survey/gimbal/pitch/cmd_pos std_msgs/msg/Float64 "{data: 0.4}"
```

| Axis | Topic (`std_msgs/Float64`) | Range |
|---|---|---|
| yaw | `/m350_survey/gimbal/yaw/cmd_pos` | ±180° |
| roll | `/m350_survey/gimbal/roll/cmd_pos` | ±45° |
| pitch | `/m350_survey/gimbal/pitch/cmd_pos` | −30° (up) to +90° (nadir); 0 is level |

**Seeing what the camera sees.** With the GUI on, the launch also opens an
`rqt_image_view` window on `/m350_survey/camera/image` (turn it off with `camera_view:=false`). To open
one by hand, for example after closing it or alongside a headless run:

```bash
ros2 run rqt_image_view rqt_image_view /m350_survey/camera/image
```

In the Gazebo GUI you can also add an *Image Display* panel (⋮ menu → Image Display) and pick
`/m350_survey/camera/image`.

The joint angles are on `/m350_survey/gimbal/joint_states`. The images are on
`/m350_survey/camera/image` and the point clouds on `/m350_survey/lidar/points`. The drone
body stays level in flight, so the gimbal needs no stabilisation. During a `follow` task the drone's
agent aims the gimbal at the target itself (overriding manual commands), and points it back
down when the task ends.

The `payload` launch argument sets how detailed the sensors are:

| `payload:=` | Camera | LiDAR |
|---|---|---|
| `light` (default) | 640×480 at 10 Hz | 180×16 rays to 100 m, 10 Hz |
| `full` | 1920×1080 at 30 Hz | 360×32 rays to 250 m, 10 Hz |

Use `full` only without the walking robots (`legged:=false`). Gazebo pauses the physics
while it renders the sensors, then runs faster than real time to catch up. The walking
policies run outside Gazebo over ROS and can't keep up with those bursts. With `full`, the G1
fell about 15 s into every test, while with `light` the fleet walked as reliably as before.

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

Each robot walks on a neural-network policy trained in Isaac Lab (`isaac/`; see
[`isaac/README.md`](isaac/README.md) for training). The network is exported to numpy, so the
ROS side needs no PyTorch. The `policy` node (`src/unitree/unitree_locomotion`) runs it at
50 Hz on the IMU, the base velocity and the joint states, and streams joint targets to
`joint_trajectory_controller`. The controller's PD gains match the ones used in training.
Drive the robot with `geometry_msgs/Twist` on `cmd_vel`:

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.5}, angular: {z: 0.5}}"
```

Commands are slew-limited (1 m/s², 2 rad/s²) and dropped to zero after 0.5 s without a message.

**Gantry start.** Between spawning and its controllers becoming active a robot's joints are not
driven. A quadruped just sits down, but the G1 topples, and under load that window lasts seconds.
So each walking robot spawns hanging on a static anchor (Gazebo's DetachableJoint). The policy
node lets go (`/<name>/gantry/detach`) once it has driven the joints into the default pose for
1 s; the robot then drops 3 cm and walks. The node also warns when policy steps arrive late in sim
time: the policies run at a fixed 50 Hz, and a CPU-starved node can trip the G1.
The base velocity comes from Gazebo's odometry plugin, which gives the true value; a real robot
would need a state estimator.

**In the mine** (`legged:=true`, the default), the full mission runs to *MISSION COMPLETE,
17/17 tasks* in about 545 s of sim time, with the G1, A2 and Go2 walking alongside the drone, the
wheeled UGV, the excavator and the haul truck. The G1 walks down the ramp for the ore sample,
scooping it with its arms (they go back to balancing for the walk: carrying it in front of its
chest, the G1 fell turning on the spot), and back up to park. The drone follows it 1 m behind and
1 m above and ends the follow when it parks. Worst tilts: G1 20°, A2 13°, Go2 8°.

**Start-up order.** Switching a robot's controllers on runs inside Gazebo's update loop and
stalls the sim for a moment. A walking robot standing on its own feet can fall over in that stall
(the G1 did, released while the A2's and Go2's controllers came up). So the launch brings the
machines up first, then the walking robots, which settle on their gantries and wait. Once every
robot's controllers are running it starts the robot agents and the DeepSeek / Gemini nodes, 5 s
later releases all the walking robots together (the policy's `wait_for_release`, signalled on
`/walkers/release` once every walker has subscribed), and starts the mission 5 s after that.

**Sim clock.** Gazebo publishes `/clock` every physics step (500 Hz). Each Python node on sim
time spends a quarter to a whole CPU core just receiving it, and that load starved the walking
policies. The fleet nodes (agents, allocator, machine drivers, DeepSeek / Gemini) therefore run on
`/clock_slow`, a 100 Hz copy from `robomining_fleet clock_throttle`; the walking policies keep the
full-rate `/clock`. Heavy programs started alongside the sim (a build, a second sim) can still
make the G1 stumble.

Wall-clock time is longer than sim time: on the test laptop that run took about 20 minutes. The sim
runs at real time except while the G1 walks the sloped ramp, where the physics engine's foot/terrain
contact checks max out a core and it slows to 0.3–0.6× real time. Switching DART to Bullet
collision restores real time but the G1 falls; ODE collision, the PGS solver and coarser or finer
terrain meshes did not help.

Measured in headless Gazebo runs (command → measured):

| Robot | Forward | Backward | Sideways | Turn on the spot | Arc | Runs |
|---|---|---|---|---|---|---|
| Go2 | 0.5 → 0.50, 1.0 → 1.02 m/s | −0.5 → −0.49 | 0.4 → 0.39 | 0.8 → 0.72 rad/s | 0.6 m/s + 0.5 rad/s → 0.61 / 0.51 | no falls, tilt < 5° |
| A2 | 0.5 → 0.49, 1.0 → 1.00 m/s | −0.5 → −0.51 | 0.4 → 0.38 | ±0.8 → 0.72 to 0.81 rad/s | 0.6 + 0.5 → 0.60 / 0.47 | 3/3 full sequences, no falls |
| G1 | 0.4 → 0.44, 0.6 → 0.61 m/s | −0.3 → −0.17 | 0.2 → 0.20 (drifts forward 0.16) | +0.6 → 0.65, −0.6 → −0.26 to −0.45 rad/s | 0.4 + 0.4 → 0.43 / 0.49 | 2/2 full sequences at real time, no falls, tilt < 19°; alternating steps, no hopping |

The A2's feet use friction 0.7 in Gazebo, inside the range it was trained on. At Gazebo's
default of 1.0 it stumbled when turning on the spot.

The earlier model-based controllers are still there as `gait:=model` (numpy only): a trot with
Raibert foot placement for the Go2 and A2, and ZMP preview walking for the G1 (≤ 0.2 m/s).

**In the mine**, the Go2, A2 and G1 are the real articulated models walking on these policies
(`legged:=true`, the default), in place of the old wheeled stand-ins. The fleet agents drive them
through the same `/<name>/cmd_vel` and `/<name>/odom` topics. `legged:=false` brings back the
wheeled stand-ins with the official meshes on top (`robomining_world/unitree_skin.py`), which is
lighter on the CPU. The physics step is 2 ms with the policies and 1 ms with `gait:=model`.

### Excavator and haul truck

`excavator_01` and `hauler_01` are built from the URDFs in `artifacts/`
([`mining_excavator.urdf.xacro`](src/machines/mining_excavator_description/urdf/mining_excavator.urdf.xacro),
[`mining_hauler.urdf.xacro`](src/machines/mining_hauler_description/urdf/mining_hauler.urdf.xacro)).
Each is spawned at launch with `gz_ros2_control` and gets everything under its namespace:

| | Excavator (`/excavator_01`) | Hauler (`/hauler_01`) |
|---|---|---|
| Controllers | `track_drive_controller` (diff drive), `arm_trajectory_controller` (swing, boom, stick, bucket) | `articulation_controller`, `dump_bed_controller`, `wheel_velocity_controller` |
| Driver | `mining_machines excavator`: `cmd_vel` to the tracks; dig and truck-loading cycles | `mining_machines hauler`: `cmd_vel` to articulated steering and wheel speeds; tipping the bed |
| From Gazebo | `odom` (world frame), `lidar/points` | `odom`, `lidar/points`, `ore/detach` (ROS to Gazebo) |

* **TF.** `robot_state_publisher` runs with `frame_prefix: <name>/`, so the machines' frames
  (`excavator_01/base_link`, `hauler_01/dump_bed`, ...) never collide.
* **Bridges.** Joint states and controllers go through `gz_ros2_control`. The bridge carries
  only odometry, the LiDAR clouds, the ore trigger and `/clock`.
* **LiDAR.** `payload:=light` (the default) gives 256×16 (excavator) and 360×16 (hauler) rays;
  `payload:=full` gives the URDFs' 512×32 and 1024×32.
* **Ore.** The excavator digs the muckpile (visual only, so the bucket works inside it) and swings
  round to tip each bucket into the truck's bed. It aims at the bed where it actually is, from the
  truck's odometry and articulation angle. The first bucket brings a 1.5 t load of ore into the
  bed: a rigid-body model, `<hauler>_ore`, which a detachable joint on the bed holds. At the dump
  the truck tips its bed, lets the joint go, and the load slides off onto the ROM pad.
* **Steering.** The articulated hauler cannot turn on the spot. When asked to, it creeps forward
  on full lock. Its wheel speeds follow the frame's real geometry, so the wheels never fight
  each other. Its routes include a straight run-in and run-out at the loading spot, and on the
  ramp it keeps 1 m right of the centreline (the small robots keep 2.5 m right), so it doesn't
  swing onto the ramp's cut shoulder on the bends.

Drive them yourself with `run_mission:=false`, for example:

```bash
ros2 topic pub -r 10 /hauler_01/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 2.0}, angular: {z: 0.2}}"
```

```bash
ros2 topic pub -1 /excavator_01/arm_gesture std_msgs/msg/String "{data: 'dig:10.0'}"
```

### Natural-language commands (DeepSeek)

`llm_commander` (in `robomining_fleet`) drives the robots from plain-English commands. It
subscribes to `/llm_prompt` (`std_msgs/String`) and sends each prompt to DeepSeek's chat API
(`deepseek-chat`) in JSON output mode. The prompt lists the robots with their speed limits and
whether they are busy. The answer is a JSON plan: a short reply plus velocity commands
(`robot`, `linear_x`, `linear_y`, `linear_z`, `angular_z`, `duration`). The plan is checked before
anything moves, then sent as `Twist` on each robot's `/<robot>/cmd_vel` at 10 Hz, followed by a
zero:

| | |
|---|---|
| Targets | a robot name, `all`, `ground` or `air` |
| Order | one robot's commands run in turn; different robots move at once |
| Limits | speeds clamped to each robot's limits; ground robots get only forward speed and yaw rate; 30 s max per command |
| Busy robots | robots running a mission task are left alone unless named (`allow_busy:=true` to override) |
| Stop | `stop`, `halt` or `all stop` stops every robot at once, without asking the LLM; a new prompt replaces the running one |
| Feedback | `/llm_response` (`std_msgs/String`, JSON): the LLM's reply, the commands sent, any warnings |

The API key is `DEEPSEEK_API_KEY` from the environment or, failing that, from a `.env` file in
the current directory or the workspace root (`DEEPSEEK_API_KEY=sk-...`). `.env` is git-ignored and
the key is never logged.

```bash
ros2 launch robomining_bringup mine_sim.launch.py run_mission:=false llm:=true
ros2 topic pub --once /llm_prompt std_msgs/msg/String "{data: 'drive the Go2 forward 3 m, then turn it around'}"
ros2 topic echo /llm_response
```

Run it with the demo mission too (`llm:=true` alone): it then only moves idle robots unless you
name one. On its own: `ros2 run robomining_fleet llm_commander --ros-args -p use_sim_time:=true`.
Robots it finds only through `/fleet/status` (no `fleet` parameter) get cautious 0.5 m/s and 0.5 rad/s
limits.

### Camera understanding and orchestration (Gemini)

`robomining_vlm`'s `vlm` node gives the fleet a vision-language model: Gemini Robotics-ER 2
(`gemini-robotics-er-2-preview`, the default; it is served on the `v1beta` API) or Gemini 3.8 Flash
(`gemini-3.8-flash`, fast general multimodal). It subscribes to every robot camera
(`/<robot>/<sensor>/image`, found automatically), turns the latest frame into JPEG (cv_bridge ->
OpenCV) and sends it through the official `google-genai` SDK in JSON mode. Ask it on `/vlm/query`
(`std_msgs/String`):

| Query | What it does |
|---|---|
| `detect: haul trucks` | object recognition: labelled boxes on `/vlm/detections` (`vision_msgs/Detection2DArray`) |
| `point: the excavator` | pointing: labelled points, placed in the world where possible |
| `how far is the excavator from the rock pile?` (plain text) or `spatial: ...` | spatial reasoning: an answer with the points it refers to |
| `orchestrate: send the A2 to inspect the excavator you can see` | multi-robot task orchestration: mission tasks queued with the task allocator |

Add `@<camera>` to pick a camera (`@go2_scout point: the ramp`; a robot name means its first camera);
the default is the M350's gimbal camera. JSON works too:
`{"task": "point", "prompt": "the ramp", "camera": "go2_scout", "model": "fast"}` (`"dispatch": false`
plans orchestration tasks without queueing them).

Answers come back on `/vlm/result` (JSON: objects, points, answer, tasks, warnings, timing) and
`/vlm/annotated` (the frame with the boxes and points drawn, e.g. in `rqt_image_view`).

**Pointing in the world.** For the M350's gimbal camera (gimbal angles from
`/<robot>/gimbal/joint_states`) and the wheeled robots' fixed cameras, each point is cast from the
camera onto the ground (heights from the nearest site node) and reported with its world position
and nearest site node; `/vlm/targets` (`geometry_msgs/PoseArray`, `world`) carries them. The walking
robots' cameras ride on a moving torso, so their points stay in the image.

**Orchestration.** The model gets the instruction, the camera images, every robot's type,
capabilities, state, position and home, the site nodes and the task types, and answers with tasks
in the mission format. Each is checked (task type, robot and capability, site nodes, dependencies)
before it is queued on `/fleet/add_tasks`, which the task allocator now accepts at run time. A task
can name a place by an image point instead of a node (it is mapped to the nearest site node), so
"inspect what the drone sees" works. Without a mission, start the allocator empty with
`mission:=none`.

The key is `GEMINI_API_KEY` or `GOOGLE_API_KEY` (or `GEMENI_API_KEY`, as in this workspace's `.env`)
from the environment or a `.env` file in the current directory or the workspace root.

```bash
ros2 launch robomining_bringup mine_sim.launch.py mission:=none vlm:=true    # vlm_model:=fast for Flash
ros2 topic pub --once /vlm/query std_msgs/msg/String "{data: 'orchestrate: fly the survey drone over the pit floor centre'}"
ros2 topic pub --once /vlm/query std_msgs/msg/String "{data: 'detect: machines and rock piles'}"
ros2 topic echo /vlm/result
ros2 run rqt_image_view rqt_image_view /vlm/annotated
```

Parameters: `model` (`er`, `fast` or a model name), `default_camera`, `cameras` (fixed topic list),
`max_image_size` (1024 px), `jpeg_quality` (85), `max_items` (10), `temperature` (0.5),
`thinking_budget` (-1: the model's default; 0 is fastest), `dispatch` (true).

### Fleet test UI (NiceGUI)

`ui/fleet_test_ui.py` is a browser UI for the running sim: NiceGUI and a ROS 2 node in one
process. Start the sim (with `llm:=true` and `vlm:=true` to use the AI tabs), then, in a sourced
terminal:

```bash
python3 ui/fleet_test_ui.py          # open http://127.0.0.1:8080  (--port, --host 0.0.0.0, --fps, --show)
```

| Tab | What it does |
|---|---|
| Fleet | live tiles from every robot camera; robot table (state, task, position, heading); task table (`/fleet/tasks`); a drive pad (turn, forward/back, climb/descend for drones, for a set time at a fraction of the robot's speed limit) |
| Commands | drive with words (`/llm_prompt`, the DeepSeek commander) and ask the cameras (`/vlm/query`: detect, point, spatial, orchestrate, per camera and model); the answers and the VLM's annotated frame |
| Prompt lab | DeepSeek and Gemini called directly over REST (`httpx.AsyncClient`), bypassing the ROS nodes, to iterate on system prompts: edit the system prompt (or load the commander's, with the current fleet), send the current camera frame (base64 JPEG) to Gemini and see the boxes and points drawn on it. A DeepSeek plan reaches the robots only through **Run on robots** |

**E-STOP** (always in the header) sends zero velocity to every robot and `all stop` to the DeepSeek
commander. The header shows how many robots are reporting and whether the API keys were found (from
the environment or `.env`; the keys are never shown).

* It runs with `ui.run(reload=False)`: NiceGUI's auto-reloader would start a second process, which
  would call `rclpy.init()` again and create duplicate ROS nodes.
* Camera frames are converted to JPEG at most `--fps` times a second per camera (default 6) and
  scaled to 480 px wide, so the UI doesn't take CPU from Gazebo; the Prompt lab sends Gemini the
  full-size frame.
* The drive pad and the robots' mission tasks both publish `cmd_vel`: a robot busy with a task will
  fight the pad. Use it on idle robots (`mission:=none`), or press E-STOP.

## Demo mission

[`mission_demo.yaml`](src/robomining_bringup/config/mission_demo.yaml), from brief Phase 3
Steps 2–3.

**Start and finish together.** The whole fleet starts parked in the staging-area lot, in
slots 6 m apart, and ends parked there again. The lot has two rows of four slots, and each
slot is entered by its own approach lane. Through-traffic is routed around the lot, so
moving robots never pass between parked ones. Slots are set in
[`fleet.yaml`](src/robomining_bringup/config/fleet.yaml), or assigned in order when left out.

The mission is sized to finish in about 10 minutes. The G1's walk down the ramp and back
(about 280 m at 0.6 m/s) is the longest job, so the other robots' jobs are kept shorter than
that, and the Go2 and A2 are pinned to theirs with `params.robot`.

1. **survey_pit**: the M350 flies a lawn-mower pattern over the pit at 30 m.
2. **patrol_rom_pad**: one loop of the ROM pad corners (Go2), then **inspect_leach_pad**: a check at its south-west corner.
3. **inspect_plant**: crusher feed and two points along the conveyor, with a dwell at each (A2).
4. **sample_1**: the G1 walks down to an ore sample, collects it and places it at the pit-floor drop zone.
   It uses its arms: to collect it reaches down in front and scoops twice, then carries the sample
   in front of its chest down to the drop zone, where it holds it out and tips it in.
   The arm gestures are scripted (`unitree_locomotion/gestures.py`); the walking policy keeps
   the legs balancing underneath.
5. **follow_g1**: after its survey the M350 follows the G1 1 m behind it and 1 m above it
   (heights are measured from the G1's pelvis, so the drone flies about 1.8 m off the ground, roughly half a metre over its head),
   turning to face it and aiming its gimbal camera at it, until the G1 has parked again.
   The gimbal then returns to nadir. It crosses the pit rim at altitude and
   only descends once it is over the G1. When the G1 turns, the drone circles round it at
   its current range rather than cutting across it. Any mission can use `type: follow` with
   `params: {target: <robot>, height: <m>, behind: <m>}`.
6. **haul_1**: depends on the sample. The UGV drives down the ramp, loads, climbs back out and dumps on the ROM pad.
7. **spot_truck**: the hauler drives down into the pit and runs in straight to the loading spot,
   side-on to the excavator.
8. **load_truck** (`type: excavate`, after spot_truck): the excavator makes two passes. In each
   it digs the muckpile, swings round, lifts the bucket over the bed and tips it in.
9. **haul_ore** (after load_truck): the hauler runs on straight past the excavator, turns for the ramp,
   climbs out and tips its load on the ROM pad, east of the UGV's dump point.

**Ramp traffic keeps right.** Ground robots on the two-way haul ramp drive a quarter of the
ramp width (2.5 m) right of its centreline, so traffic going up and coming down never meets
head-on. Moving ground robots also keep their distance: each agent follows the others' poses on
`/fleet/status` (5 Hz) and slows down, stopping if it has to, when a busy ground robot is less than
10 m ahead in its lane. Before these rules the 3 m/s hauler knocked the walking G1 over, once
head-on and once from behind.

The allocator assigns each ready task to the idle robot with the right capability and the
shortest route. Dependencies, priorities and one retry are handled automatically.

10. **return_home_<robot>** (generated by `finish: {return_home: true}`): each robot drives
   back to its own slot once no remaining task could still need it (the excavator's home is
   its dig face). The drone climbs
   vertically before leaving the lot, flies over at cruise altitude and descends vertically
   onto its slot. Robots that finish early go home early, so arrivals are staggered. The
   mission is complete only when the whole fleet is parked together again.

## Tests

```bash
python3 -m pytest src/robomining_world/test src/robomining_fleet/test src/machines/mining_machines/test src/unitree/test src/unitree/unitree_locomotion/test src/robomining_vlm/test src/robomining_bringup/test ui/test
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

* **A walking robot falls over (the G1 ends up on its back).** The walking policies run over
  ROS outside Gazebo and need the sim to step evenly. Heavy sensor rendering, such as
  `payload:=full`, or a heavily loaded machine (for example two sims at once) makes Gazebo
  step unevenly, and the G1 is the first to fall. Use the default `payload:=light` and run one
  sim at a time.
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
