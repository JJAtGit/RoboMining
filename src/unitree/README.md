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
and A2 kp 300 / kd 6, which keeps the standing sag under 5°. The G1 uses 150 / 4 on the
hips, knees and waist, 40 / 2 on the ankle pitch, and 40 / 1 on the shoulders and elbows.
Its **ankle-roll and wrist-roll joints use kd 0.3**.

PD in torque, computed at the controller rate (1 kHz), is only stable while kd·dt/I < 2,
where I is the effective inertia of everything beyond the joint about its axis.
`joint_inertia.py` computes I from the URDF. The G1 ankle roll has I ≈ 3.9e-4 kg·m², so
kd = 2 made it oscillate against its joint limits. `test_pd_gains_are_stable_at_the_control_rate`
keeps every joint within half that bound.

## Regenerating the ros2_control files

`<robot>.ros2_control.xacro` and the controller and stand-pose YAMLs were generated from
the upstream joint list; the gains were then tuned by hand. `test/test_descriptions.py` checks that they still match it:
joint sets, effort limits, and stand poses within the joint limits.
