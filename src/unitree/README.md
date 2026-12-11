# Official Unitree models for ROS 2 Jazzy + Gazebo Harmonic

| Package | Upstream (unitreerobotics/unitree_ros) | Joints | Base link |
|---|---|---|---|
| `go2_description` | `robots/go2_description/urdf/go2_description.urdf` | 12 | `base` |
| `a2_description` | `robots/a2_description/urdf/a2.urdf` | 12 | `base_link` |
| `g1_description` | `robots/g1_description/g1_29dof_rev_1_0.urdf` (G1 EDU, 29-DOF) | 29 | `pelvis` |

Upstream is BSD-3-Clause; the import copies its licence to `LICENSE.unitree` in each package.

## What is committed and what is imported

* **Committed**: `package.xml`, `CMakeLists.txt`, `urdf/<robot>.urdf.xacro`,
  `urdf/<robot>.ros2_control.xacro`, `config/<robot>_controllers.yaml`,
  `config/<robot>_stand_pose.yaml`, and the env hook that adds the share directory to
  `GZ_SIM_RESOURCE_PATH`, so Gazebo can resolve `package://` mesh URIs.
* **Imported** (gitignored, about 60 MB of meshes): `urdf/<stem>_upstream.urdf`,
  `meshes/` and `LICENSE.unitree`. Fetch them with:

```bash
python3 src/unitree/import_unitree_assets.py
```

The script pins `UPSTREAM_COMMIT`. To move to a newer upstream, change the commit, re-run
the script, run `pytest src/unitree/test`, and check the stand pose and gains.

## Adapting from ROS 1

* Mesh paths: G1's `meshes/x.STL` and A2's `../meshes/x.STL` (relative paths) and Go2's
  `package://go2_description/dae/` are all rewritten to `package://<pkg>/meshes/`.
* The Gazebo Classic plugins in the Go2 xacro (`libgazebo_ros_control.so`, the force and
  IMU plugins) are not used. We take the flattened Go2 URDF, which has none, and add
  `gz_ros2_control-system` plus a Gazebo Sim IMU sensor.
* ROS 1 `transmission` / `EffortJointInterface` becomes a `<ros2_control>` block with an
  `effort` command interface. Its min/max come from the upstream joint effort limit.

## Controllers

* `joint_state_broadcaster`
* `joint_trajectory_controller` (active): effort command interface with PD gains, holding
  the stand pose. The gains are tuned for simulation only.
* `joint_effort_controller` (inactive): raw torques for an external locomotion controller.

The controller YAML uses `/**/` keys, so the same file works under any namespace
(`unitree_gz.launch.py namespace:=g1_01`).

## PD gains

The gains are tuned for simulation; Unitree's real-robot gains differ. Go2 uses kp 100 / kd 2
and A2 kp 300 / kd 6, which keeps the standing sag under 5°. The G1 is stiffer so it can
walk: hips and knees 800 (kd 15, hip yaw kd 8), waist 400 / 10, ankles 300 (pitch kd 1.5,
**roll kd 0.3**), and 40 / 1 on the shoulders and elbows. With these gains it stands
unaided.

The walker streams set-points, so the trajectory controller sets
`allow_nonzero_velocity_at_trajectory_end` (otherwise moving set-points are rejected).
It also sets `interpolate_from_desired_state`; without it, each new set-point starts from
the measured angle, which cancels most of the PD stiffness.

PD in torque, computed at the controller rate (1 kHz), is only stable while kd·dt/I < 2,
where I is the effective inertia of everything beyond the joint about its axis.
`joint_inertia.py` computes I from the URDF. The G1 ankle roll has I ≈ 3.9e-4 kg·m², so
kd = 2 made it oscillate against its joint limits. `test_pd_gains_are_stable_at_the_control_rate`
keeps every joint within half that bound.

## Walking (`unitree_locomotion`)

`walker` node: `cmd_vel` (Twist, body frame) + `imu` + `joint_states` in,
`joint_trajectory_controller/joint_trajectory` out at 200 Hz. Started by
`unitree_gz.launch.py` (`walk:=true`).

* `kinematics.py`: URDF FK, Jacobians, damped least-squares IK and whole-body CoM in numpy.
* `quadruped.py` (Go2, A2): trot, duty 0.6, with the footprint centred under the CoM.
  Swing feet land at a Raibert target. Leg odometry feeds an integral speed correction
  for foot slip, and the IMU levels the body.
* `biped.py` (G1): ZMP preview control on a linear inverted pendulum, with a 1.2 s
  preview. Footsteps are re-planned from the latest command at every touchdown.
  * 6-DoF leg IK and load compensation (τ = Jᵀ·F per stance leg, sent as τ/kp).
  * Ankle PD on torso tilt, heading hold from the IMU yaw, and the measured CoM (IMU +
    encoders) pulled into the preview state.
  * The wrapper xacro gives the G1 flat soles matching the foot mesh footprint. Upstream's
    four 5 mm contact spheres tripped it.

The G1 is limited to 0.2 m/s and 0.4 rad/s and does not side-step. A trained RL policy
(unitree_rl_gym) on `joint_effort_controller` is the way to get beyond that.

## Regenerating the ros2_control files

`<robot>.ros2_control.xacro` and the controller and stand-pose YAMLs were generated from
the upstream joint list; the gains were then tuned by hand. `test/test_descriptions.py` checks that they still match it:
joint sets, effort limits, and stand poses within the joint limits.
