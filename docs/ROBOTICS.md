# Robotics task coverage · STE-3792

Reference inventory on 2026-12-13 from [Newton at 94cec307](https://github.com/newton-physics/newton/tree/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples).
All 133 Python example entry points are linked by directory below. This includes adjacent physics research,
validation and viewer tools. The links identify tasks to investigate. No Newton code, assets or weights
are needed to run the local controls. No Newton example is claimed equivalent.

## First playable controls

- [Servo arm](../examples/reach-scene.ts) uses closed-form planar inverse kinematics and two torque-limited
  hinges. [Test](../tests-gpu/reach.gpu.test.ts) measures the actual tip from the forearm pose under gravity.
  It has no payload, imported robot, joint-limit planner or obstacle avoidance.
- [Table pickup](../examples/table-grip-scene.ts) uses contact on a prepared upright edge.
  [Test](../tests-gpu/table-grip.gpu.test.ts) compares open pads and zero pad friction. The pads are
  kinematic. For motor coupling and flat pickup see below. The [towel fold](../examples/towel-fold-scene.ts)
  still uses temporary pins.

## December 13 controls

- [Pick and place](../examples/physics-lab.html?mode=pick-place) runs a
  [five-hinge arm](../examples/pick-place-scene.ts) with a free box. Compare open jaws
  and zero jaw friction. [Regression](../tests-gpu/pick-place.gpu.test.ts).
- [URDF](../examples/urdf-chain.ts) parses a serial kinematic subset. Call
  `parseUrdfChain(xml).forward(new Map([['elbow', radians]]))` with every independent
  joint. Up to 64 fixed/revolute joints, XYZ/RPY, limits, upstream mimic and translated
  diagonal inertia. Use the tree reader below to include collision geometry. Outputs use the original root frame.
- [Tactile pad](../examples/tactile-pad.ts) projects normal forces onto a fixed horizontal
  8 × 6 grid. Await sample after stepping and before advancing again. Missing data retains
  a reason. Cell pressure is an average over the cell, without a compliant skin model.
- [Wheel controller](../examples/wheel-policy.ts) maps measured poses to bounded differential
  drive motor commands. The [tests](../tests/wheel-policy.test.ts) use ideal rolling.
  Tyre contact, slip, locomotion on terrain and trained policies remain open.

## Motorized cloth and dynamic chains

[Arm cloth pickup](../examples/physics-lab.html?mode=arm-cloth) closes five motorized
hinges around a prepared upright edge, lifts and releases without pins. Compare
the open and frictionless controls. [GPU test](../tests-gpu/arm-cloth.gpu.test.ts).

[buildUrdfWorld](../examples/urdf-world.ts) takes the parsed chain and a Map of
explicit link-aligned boxes centred on each centre of mass. Use a fixed base,
zero initial angles, limits containing zero strictly inside (−π, π), no mimic.
Use URDF mass and diagonal inertia or provide density and centre for each
moving box. The root frame is the simulation frame. Set gravity accordingly.
Call `robot.advance(targets)` once per step with all independent joint angles.
Effort caps motor torque and velocity limits command slew. After world.read(),
`robot.linkFrame(name)` reports the simulated link transform. Call robot.remove()
when finished. See the [two-link example](../tests-gpu/urdf-world.gpu.test.ts).
For branches, use `parseUrdfTree(xml)` and pass the tree to
`buildUrdfWorld(world, tree, collisionProxies(tree, 500))`. The density in kg/m³
applies to moving links lacking inertial data. Supply one link-aligned box,
sphere or Z-axis cylinder per link, centred at its centre of mass. Cylinders
require native hulls. See the [branch test](../tests-gpu/urdf-tree.gpu.test.ts).

[Position IK](../examples/urdf-ik.ts) accepts serial and branched models.
Call `solveUrdfIk(tree, tipName, localOffset, rootTarget)` with Three Vector3
points in metres. Only drives affecting the selected tip are adjusted. Inspect
`distance` before sending `positions` to the motors. A result of `unreachable`
means the bounded search missed tolerance. It returns the closest candidate it
found. Kinematic mimic limits apply during search. Dynamic mimic, orientation
targets and obstacle planning remain unsupported.

[Flat pickup](../examples/physics-lab.html?mode=flat-cloth) starts with a flat
swatch entirely above the table. The jaws gather a crease, pinch, lift and
release on a fixed schedule. Compare open jaws and zero friction at the same
timestep. [Regression](../tests-gpu/flat-cloth.gpu.test.ts). No pins, slip
feedback or folding motion are used in this scene.

## Development order

1. Extend flat pickup with slip feedback and a pin-free fold.
2. Test URDF
   import and multi-link IK on the same chain before increasing degrees of freedom. Reuse the tabletop
   controls for cloth, cable and soft objects.
3. Add sensor feedback, tendons and dexterous grasping. Validate mobile and legged tasks against recorded
   commands before introducing learned policies. Track coupled and differentiable backends separately.

For each task record start state, target, commands, timestep, device, captured observations and failure
thresholds before testing. A control must exercise the intended physical mechanism. Track numerical,
visual and performance acceptance separately.

## Reference checklist

### robot

Run each named morphology with bounded tracking error, base drift and fall detection. Check the mobile base and policy-driven scenes separately.

- [ ] [robot allegro hand](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_allegro_hand.py)
- [ ] [robot anymal c walk](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_anymal_c_walk.py)
- [ ] [robot anymal d](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_anymal_d.py)
- [ ] [robot asroballet](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_asroballet.py)
- [ ] [robot cartpole](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_cartpole.py)
- [ ] [robot g1](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_g1.py)
- [ ] [robot h1](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_h1.py)
- [ ] [robot omniwheel](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_omniwheel.py)
- [ ] [robot panda hydro](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_panda_hydro.py)
- [ ] [robot policy](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_policy.py)
- [ ] [robot ur10](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/robot/example_robot_ur10.py)

### controllers

Track a Cartesian path and a contact-force target. Record tracking and force errors, saturation and joint-limit violations.

- [ ] [controller differential ik](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/controllers/example_controller_differential_ik.py)
- [ ] [controller joint impedance heterogeneous](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/controllers/example_controller_joint_impedance_heterogeneous.py)
- [ ] [controller operational space hybrid force motion](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/controllers/example_controller_operational_space_hybrid_force_motion.py)

### ik

Add importable chains and joint limits. Measure reachable and infeasible targets, then count stable placements without teleports.

- [ ] [ik cube stacking](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/ik/example_ik_cube_stacking.py)
- [ ] [ik custom](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/ik/example_ik_custom.py)
- [ ] [ik franka](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/ik/example_ik_franka.py)
- [ ] [ik h1](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/ik/example_ik_h1.py)

### cloth

Move from a prepared edge to a flat sheet. Release, count crossings and measure the resting fold. Add robot dressing, rollers and bending controls separately.

- [ ] [cloth bending](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cloth/example_cloth_bending.py)
- [ ] [cloth franka](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cloth/example_cloth_franka.py)
- [ ] [cloth h1](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cloth/example_cloth_h1.py)
- [ ] [cloth hanging](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cloth/example_cloth_hanging.py)
- [ ] [cloth poker cards](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cloth/example_cloth_poker_cards.py)
- [ ] [cloth rollers](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cloth/example_cloth_rollers.py)
- [ ] [cloth style3d](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cloth/example_cloth_style3d.py)
- [ ] [cloth twist](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cloth/example_cloth_twist.py)

### softbody

Grip a deformable volume and release it. Check inversion, residual strain and slip.

- [ ] [softbody franka](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/softbody/example_softbody_franka.py)
- [ ] [softbody hanging](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/softbody/example_softbody_hanging.py)

### multiphysics

Couple arm and payload in both directions. Measure cable slip, sort completion and interface residuals separately for each solver pairing.

- [ ] [admm contact solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_admm_contact_solver.py)
- [ ] [balls dropped into bag](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_balls_dropped_into_bag.py)
- [ ] [franka cable ik pick place](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_franka_cable_ik_pick_place.py)
- [ ] [kamino mujoco admm solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_kamino_mujoco_admm_solver.py)
- [ ] [mujoco franka vbd cable admm solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_mujoco_franka_vbd_cable_admm_solver.py)
- [ ] [mujoco mpm coupled solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_mujoco_mpm_coupled_solver.py)
- [ ] [mujoco vbd admm solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_mujoco_vbd_admm_solver.py)
- [ ] [mujoco vbd coupled solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_mujoco_vbd_coupled_solver.py)
- [ ] [mujoco xpbd coupled solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_mujoco_xpbd_coupled_solver.py)
- [ ] [parcel sorting conveyor](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_parcel_sorting_conveyor.py)
- [ ] [proxy joint gripper](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_proxy_joint_gripper.py)
- [ ] [rigid soft contact](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_rigid_soft_contact.py)
- [ ] [softbody dropping to cloth](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_softbody_dropping_to_cloth.py)
- [ ] [softbody gift](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_softbody_gift.py)
- [ ] [vbd dat rigid soft](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_vbd_dat_rigid_soft.py)
- [ ] [vbd mpm coupled solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_vbd_mpm_coupled_solver.py)
- [ ] [xpbd mpm coupled solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_xpbd_mpm_coupled_solver.py)
- [ ] [xpbd vbd coupled solver](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/multiphysics/example_xpbd_vbd_coupled_solver.py)

### surface_gripper

Test seal acquisition, lift, break load and release on flat and curved surfaces.

- [ ] [surface gripper](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/surface_gripper/example_surface_gripper.py)

### tendon

Verify routed length, pulley ratios, moment arms, slip and work against analytic controls.

- [ ] [tendon 3d routing](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/tendon/example_tendon_3d_routing.py)
- [ ] [tendon arm](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/tendon/example_tendon_arm.py)
- [ ] [tendon capstan friction](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/tendon/example_tendon_capstan_friction.py)
- [ ] [tendon mujoco switch](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/tendon/example_tendon_mujoco_switch.py)
- [ ] [tendon pinhole](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/tendon/example_tendon_pinhole.py)
- [ ] [tendon pulley](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/tendon/example_tendon_pulley.py)

### sensors

Compare timestamped contact, tactile, IMU and calibrated depth observations against known trajectories.

- [ ] [sensor camera](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/sensors/example_sensor_camera.py)
- [ ] [sensor contact](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/sensors/example_sensor_contact.py)
- [ ] [sensor imu](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/sensors/example_sensor_imu.py)
- [ ] [sensor tactile](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/sensors/example_sensor_tactile.py)

### cable

Check sliding, twist, hysteresis, junctions and piles before cable manipulation.

- [ ] [cable bundle hysteresis](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cable/example_cable_bundle_hysteresis.py)
- [ ] [cable cross slide table](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cable/example_cable_cross_slide_table.py)
- [ ] [cable initial rest pose](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cable/example_cable_initial_rest_pose.py)
- [ ] [cable pile](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cable/example_cable_pile.py)
- [ ] [cable plectoneme](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cable/example_cable_plectoneme.py)
- [ ] [cable twist](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cable/example_cable_twist.py)
- [ ] [cable y junction](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/cable/example_cable_y_junction.py)

### contacts

Test insertions and grasp contact with measured penetration, friction and force. Stacking alone cannot qualify connectors.

- [ ] [adaptive collision](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_adaptive_collision.py)
- [ ] [balance bird](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_balance_bird.py)
- [ ] [brick stacking](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_brick_stacking.py)
- [ ] [contacts rj45 plug](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_contacts_rj45_plug.py)
- [ ] [domino spiral](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_domino_spiral.py)
- [ ] [newton cradle](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_newton_cradle.py)
- [ ] [nut bolt hydro](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_nut_bolt_hydro.py)
- [ ] [nut bolt sdf](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_nut_bolt_sdf.py)
- [ ] [pyramid](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/contacts/example_pyramid.py)

### basic

Start with URDF frames, joint axes, mass and mimic ratios. Keep viewer and recording tools separate from dynamics.

- [ ] [basic conveyor](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_conveyor.py)
- [ ] [basic conveyor forces](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_conveyor_forces.py)
- [ ] [basic dzhanibekov](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_dzhanibekov.py)
- [ ] [basic heightfield](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_heightfield.py)
- [ ] [basic joints](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_joints.py)
- [ ] [basic mimic joint](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_mimic_joint.py)
- [ ] [basic multi solver overlay](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_multi_solver_overlay.py)
- [ ] [basic pendulum](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_pendulum.py)
- [ ] [basic plotting](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_plotting.py)
- [ ] [basic shapes](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_shapes.py)
- [ ] [basic urdf](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_urdf.py)
- [ ] [basic viewer](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_basic_viewer.py)
- [ ] [recording](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_recording.py)
- [ ] [replay viewer](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/basic/example_replay_viewer.py)

### selection

Validate indexed reads and writes across heterogeneous articulated environments with zero cross-environment leakage.

- [ ] [selection articulations](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/selection/example_selection_articulations.py)
- [ ] [selection cartpole](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/selection/example_selection_cartpole.py)
- [ ] [selection materials](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/selection/example_selection_materials.py)
- [ ] [selection multiple](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/selection/example_selection_multiple.py)

### kamino

Measure loop closure, constraint drift and energy on mechanisms before legged rigs.

- [ ] [kamino basic dr testmech](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/kamino/example_kamino_basic_dr_testmech.py)
- [ ] [kamino basic fourbar](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/kamino/example_kamino_basic_fourbar.py)
- [ ] [kamino basic heterogeneous](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/kamino/example_kamino_basic_heterogeneous.py)
- [ ] [kamino earworm flowers](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/kamino/example_kamino_earworm_flowers.py)
- [ ] [kamino robot anymal d](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/kamino/example_kamino_robot_anymal_d.py)
- [ ] [kamino robot dr legs](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/kamino/example_kamino_robot_dr_legs.py)

### steel

Compare repeated arm trajectories, sleep and wake on identical commands.

- [ ] [steel determinism arms](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/steel/example_steel_determinism_arms.py)
- [ ] [steel sleeping](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/steel/example_steel_sleeping.py)

### mujoco

Use named comparison fixtures and document backend differences for flexibility and sleep.

- [ ] [mujoco flex](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mujoco/example_mujoco_flex.py)
- [ ] [mujoco sleeping](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mujoco/example_mujoco_sleeping.py)

### mpm

Deformable terrain and material handling require new material and coupling work. Measure mass conservation and contact forces.

- [ ] [mpm anymal](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_anymal.py)
- [ ] [mpm beam twist](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_beam_twist.py)
- [ ] [mpm grain rendering](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_grain_rendering.py)
- [ ] [mpm granular](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_granular.py)
- [ ] [mpm multi material](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_multi_material.py)
- [ ] [mpm pinch carry](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_pinch_carry.py)
- [ ] [mpm snow ball](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_snow_ball.py)
- [ ] [mpm twoway coupling](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_twoway_coupling.py)
- [ ] [mpm viscous](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_viscous.py)
- [ ] [mpm water dam break](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/mpm/example_mpm_water_dam_break.py)

### diffsim

Check gradients against finite differences before optimizing movement. Forward stepping alone is insufficient.

- [ ] [diffsim anymal backflip](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/diffsim/example_diffsim_anymal_backflip.py)
- [ ] [diffsim ball](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/diffsim/example_diffsim_ball.py)
- [ ] [diffsim bear](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/diffsim/example_diffsim_bear.py)
- [ ] [diffsim cloth](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/diffsim/example_diffsim_cloth.py)
- [ ] [diffsim drone](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/diffsim/example_diffsim_drone.py)
- [ ] [diffsim soft body](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/diffsim/example_diffsim_soft_body.py)
- [ ] [diffsim spring cage](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/diffsim/example_diffsim_spring_cage.py)

### vbd

Run analytic cable, cloth and gripper tests with matched units and timestep. Record force and deformation errors.

- [ ] [cable bend stiffness](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cable_bend_stiffness.py)
- [ ] [cable bend twist analytic](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cable_bend_twist_analytic.py)
- [ ] [cable dahl hysteresis](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cable_dahl_hysteresis.py)
- [ ] [cable michell threshold](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cable_michell_threshold.py)
- [ ] [cable torsion material mapping](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cable_torsion_material_mapping.py)
- [ ] [cable twist buckling](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cable_twist_buckling.py)
- [ ] [cable twist transfer](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cable_twist_transfer.py)
- [ ] [cloth stiff material hanging](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cloth_stiff_material_hanging.py)
- [ ] [cloth stiff material stretch](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_cloth_stiff_material_stretch.py)
- [ ] [rigid contact friction](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_rigid_contact_friction.py)
- [ ] [vbd gripper soft grid](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_vbd_gripper_soft_grid.py)
- [ ] [vbd gripper soft triangle](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_vbd_gripper_soft_triangle.py)
- [ ] [vbd rigid rigid contact](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_vbd_rigid_rigid_contact.py)
- [ ] [vbd soft rigid contact](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_vbd_soft_rigid_contact.py)
- [ ] [vbd soft rigid mix contact](https://github.com/newton-physics/newton/blob/94cec307f6b4cd62a1dc563bdb2e22cc6a559ccb/newton/examples/vbd/example_vbd_soft_rigid_mix_contact.py)
