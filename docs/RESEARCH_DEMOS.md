# From research to playable scenes

Start with [the research gallery](https://three-avbd.vercel.app/examples/?path=study). These are the 47 distinct references in the two December 14 reviews, including software, talks and a book. Each section groups related reading. A demo exercises only the methods described in its caption.

For implementation details, departures, discarded approaches and the depth of the review, see [rigid bodies and collisions](RESEARCH_RIGID.md) and [deformables and rendering](RESEARCH_DEFORMABLES.md). Some sources were checked only for bibliographic details.

## Solver accuracy

Run [Figures 2 and 4 and the hanging chain](https://three-avbd.vercel.app/examples/paper-cases.html) on the CPU. Save both methods’ final-second readings after 1,200 steps. The first and third cases have analytic targets. Figure 4 uses a 100-iteration AVBD reference.

The [3D examples](https://three-avbd.vercel.app/examples/?group=large) adapt AVBD scenes. Open [Fig. 1, brick ring](https://three-avbd.vercel.app/index.html?scene=Brick%20Ring%20%2828k%29), [Fig. 3, brick walls](https://three-avbd.vercel.app/index.html?scene=Brick%20Walls%20%2827k%29), [Fig. 7, heavy pendulum](https://three-avbd.vercel.app/index.html?scene=Heavy%20Pendulum), [Fig. 12, chain mail](https://three-avbd.vercel.app/index.html?scene=Chain%20Mail%20%281.6k%29), [Fig. 13, breakable wall](https://three-avbd.vercel.app/index.html?scene=Breakable%20Wall%20%28600%29) or [Fig. 14, ragdolls](https://three-avbd.vercel.app/index.html?scene=Ragdolls%20on%20Cloth%20%2824k%29). Ring and walls start at reduced counts. The ragdolls land on jointed plates. Check the [scene constructors](../src/avbd3d/bench-scenes.ts) before comparing counts.

- [Augmented Vertex Block Descent](https://doi.org/10.1145/3731195)
- [Vertex Block Descent](https://doi.org/10.1145/3658179)
- [Detailed Rigid Body Simulation with Extended Position Based Dynamics](https://doi.org/10.1111/cgf.14105)
- [Geometric Stiffness for Real-time Constrained Multibody Dynamics](https://doi.org/10.1111/cgf.13122)
- [Post-Stabilization for Rigid Body Simulation with Contact and Constraints](https://doi.org/10.1109/ROBOT.2003.1242171)

## Contact and collision detection

Explore the [eleven SDF scenes](https://three-avbd.vercel.app/sdf-released.html) including gears, chairs and deformed boxes. Check [what has been reproduced](SDF_REPRODUCTION_STATUS.md). The [cloth crossing counter](https://three-avbd.vercel.app/examples/nedo-twist.html) exposes a limitation of point contact. OGC and C-IPC are related research, not the algorithms running that demo.

- [Real-Time Collision Handling for Signed Distance Fields via Caching and Importance Sampling](https://savant117.github.io/sdf-dcd-demo/paper.pdf)
- [Continuous Collision](https://box2d.org/files/ErinCatto_ContinuousCollision_GDC2013.pdf)
- [Numerical Methods](https://box2d.org/files/ErinCatto_NumericalMethods_GDC2015.pdf)
- [The Separating Axis Test between Convex Polyhedra](https://gdcvault.com/play/1017646/)
- [Real-Time Collision Detection](https://realtimecollisiondetection.net/)
- [Reentrant Polygon Clipping](https://doi.org/10.1145/360767.360802)
- [A Fast Procedure for Computing the Distance Between Complex Objects in Three-Dimensional Space](https://doi.org/10.1109/56.2083)
- [Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces](https://doi.org/10.1007/s003710050084)
- [Convex Body Collision Detection Using the Signed Distance Function](https://doi.org/10.1016/j.cad.2024.103685)
- [Offset Geometric Contact](https://doi.org/10.1145/3731205)
- [Codimensional Incremental Potential Contact](https://doi.org/10.1145/3450626.3459767)
- [Approximate Convex Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search](https://arxiv.org/abs/2205.02961)

## Cloth and soft bodies

Try the NeDO-inspired [wrapping sheets](https://three-avbd.vercel.app/examples/nedo-sheets.html), [paired beams](https://three-avbd.vercel.app/examples/nedo-beams.html), [ball drop](https://three-avbd.vercel.app/examples/nedo-squishy.html) and [twist](https://three-avbd.vercel.app/examples/nedo-twist.html). The [Web-Sim comparison](https://three-avbd.vercel.app/examples/nedo-web-sim.html) also runs on three-avbd. None of these loads a trained NeDO model. For game applications, try [capes](https://three-avbd.vercel.app/examples/cape-crowd.html) and [jelly](https://three-avbd.vercel.app/examples/jelly-pour.html).

- [Stable Neo-Hookean Flesh Simulation](https://doi.org/10.1145/3180491)
- [A Quadratic Bending Model for Inextensible Surfaces](https://doi.org/10.2312/SGP/SGP06/227-230)
- [Discrete Shells](https://doi.org/10.2312/SCA03/062-067)
- [Long Range Attachments: A Method to Simulate Inextensible Clothing in Computer Games](https://doi.org/10.2312/SCA/SCA12/305-310)
- [A General Two-Stage Initialization for Sag-Free Deformable Simulations](https://doi.org/10.1145/3528223.3530165)
- [Large Steps in Cloth Simulation](https://doi.org/10.1145/280814.280821)
- [Semi-implicit methods for the dynamics of elastic sheets](https://arxiv.org/abs/1904.09198)
- [Neural Deformable Optimizer](https://zhoujingyu.com/nedo/)

## Rods, hair and characters

Move the head in [Hair](https://three-avbd.vercel.app/examples/hair.html) to test the independent Cosserat strand solver. Only guides collide. Hair-mesh experiments and rendering references are discussed separately in the review. Use the [character editor](https://three-avbd.vercel.app/examples/character-editor.html) for weighted attachments.

- [Stable Cosserat Rods](https://doi.org/10.1145/3721238.3730618)
- [Hair Meshes](https://doi.org/10.1145/1618452.1618512)
- [Real-Time Hair Mesh Simulation](https://doi.org/10.1145/2856400.2856412)
- [Game-Ready Hair in Minutes! Hair Mesh Modeling with Physics](https://doi.org/10.1145/3799821.3820913)
- [Real-Time Hair Rendering with Hair Meshes](https://doi.org/10.1145/3641519.3657521)
- [A Practical Model for Hair Mutual Interactions](https://doi.org/10.1145/545261.545273)
- [Light Scattering from Human Hair Fibers](https://doi.org/10.1145/882262.882345)
- [Dual Scattering Approximation for Fast Multiple Scattering in Hair](https://doi.org/10.1145/1360612.1360631)
- [Deep Opacity Maps](https://doi.org/10.1111/j.1467-8659.2008.01165.x)
- [SMPL: A Skinned Multi-Person Linear Model](https://doi.org/10.1145/2816795.2818013)

## Parallel algorithms and numerical tools

Compare [recorded timings](https://three-avbd.vercel.app/results.html) and [measure your GPU](https://three-avbd.vercel.app/bench3d.html). Record the adapter, workload and solver settings. These are whole-scene measurements. The gallery does not time each algorithm independently.

- [A Parallel Graph Coloring Heuristic](https://doi.org/10.1137/0914041)
- [Data Parallel Algorithms](https://doi.org/10.1145/7902.7903)
- [A High-Performance Connected Components Implementation for GPUs](https://doi.org/10.1145/3208040.3208041)
- [Fast BVH Construction on GPUs](https://doi.org/10.1111/j.1467-8659.2009.01377.x)
- [A Simplex Method for Function Minimization](https://doi.org/10.1093/comjnl/7.4.308)
- [A Stochastic Approximation Method](https://doi.org/10.1214/aoms/1177729586)
- [PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms for Random Number Generation](https://www.pcg-random.org/paper.html)

## Robotics and engine comparisons

Try [picking up a cloth edge](https://three-avbd.vercel.app/examples/physics-lab.html?mode=arm-cloth) with and without friction. This is programmed motion with a prepared edge. Newton supplies task ideas. For a matched engine comparison, open [Rapier and three-avbd](https://three-avbd.vercel.app/compare-side.html) and check [the quality criteria](COMPARISON.md).

- [Manipulator Inverse Kinematic Solutions Based on Vector Formulations and Damped Least-Squares Methods](https://doi.org/10.1109/TSMC.1986.289285)
- [ROS urdfdom](https://github.com/ros/urdfdom)
- [Newton Physics](https://github.com/newton-physics/newton)
- [Box2D-Lite](https://github.com/erincatto/box2d-lite)
- [GPU Rigid Bodies in PhysX](https://developer.download.nvidia.com/assets/gameworks/downloads/regular/GDC17/Game_Physics_on_the_GPU_with_PhysX3_GDC17_FINAL.pdf)
