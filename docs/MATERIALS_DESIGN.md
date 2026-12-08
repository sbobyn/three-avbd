# Physics materials: one contract for how things behave, and material-driven cooking — design proposal, 2026-12-08

Status: **proposal, awaiting the owner's decisions (§9). No library, shader, solver, test or fixture is changed by
it.** Part of STE-3770 (the lead will link a tracking issue). Source inspected: `origin/main` at `ed3fa12`; every
`file:line` below is at that commit. three-destruction was read, not edited, at its `origin/main` `aaf77bb`.

The owner's direction (Steven, 2026-12-08): objects behave a particular way because you fill out their material
properties, as in high-end engines (Unreal Chaos physical materials, Houdini Vellum, RBD and Bullet), with a
simplification system so that a high-poly mesh is filtered into the right simulation representation for its material.

What was run: reads and greps of this repository and of three-destruction, and lookups of public engine documentation
(§2, Sources). **Nothing was executed: no test, build, GPU step, browser or page.** Every value in a preset table is a
proposal until its calibration test (§3.3) has run. What I did not verify is in §10.

## Conclusion first

- **Most per-object physics already exists, spread over eight option types in five unit systems.** Density, friction,
  velocity damping, Young's modulus and Poisson's ratio, cloth stretch, bending, strain limits, element damping, joint
  yield and break thresholds all exist (§1). What is missing is one place that names them, gives them consistent SI
  units, and lets a name like `'rubber'` fill them in.
- **There is no restitution anywhere in `src/lib`.** It is not a cheap addition: the repository's own restitution
  experiment (G2, STE-3329) failed its unchanged 5% rebound-height gate on every 3D-like parameter set
  ([RESTITUTION_DESIGN](RESTITUTION_DESIGN.md) §13 and §16). The standard approach in position-based solvers, a
  velocity-level pass after the solve, is the most promising next method. It needs per-contact storage and a pass
  that do not exist yet (§1.3). **Restitution is not a v0.5 item.**
- **Proposed contract: `PhysicsMaterial`, plain JSON-compatible data in SI units with a version field.** It has
  common fields (density, friction, restitution, damping), one optional block per kind (`rigid`, `solid` for tets,
  `cloth`, `rod`) and namespaced extension slots (`extensions['three-destruction']` for fracture). It is sugar: it
  resolves to the options the World takes today, explicit options always win, and a World built from a material must
  step bit for bit like the same World written by hand (§3).
- **Every preset carries a calibration test that proves it behaves as named:** mass, slide distance and stick angle
  for rigid presets; self-weight sag and stretch for solids; hang strain and the textile industry's cantilever bending
  test for cloth; stretch under load for rods. Rebound tests for restitution stay pending until G2 passes (§3.3).
- **Material-driven cooking extends `cookCollider` rather than replacing it.** A new `cookBody(source, { material,
  budget })` picks the kind from the material and the representation from the budget: the existing collider ladder for
  rigid; a voxel-lattice tet mesh from the closed surface for soft bodies (no TetGen or fTetWild, for licence reasons);
  the render mesh as is, or a UV-space grid, for cloth; a resampled polyline for rods. The report and the sidecar
  grow per-kind blocks under a version bump that only specs using them take (§4).
- **three-destruction boundary:** three-avbd owns the physical block; destruction owns fracture, looks and sound in
  its extension slot. Its core entry stays free of any three-avbd import (its lead's hard requirement): it mirrors the
  versioned JSON schema in its own types and checks them against fixtures that three-avbd publishes; its `/avbd` entry
  does the resolution through three-avbd (§5).
- **Smallest first slice, cheap enough for v0.5:** a dependency-free `three-avbd/materials` entry with the types,
  validation, merge rules, rigid presets and pure functions that turn a material into today's options, plus the
  bit-identity test and the rigid calibration tests. No World, shader or spec change (§8, M1).

## Terms

- **Material:** the physical properties a thing is made of, independent of its shape and size.
- **Kind:** how the solver represents a thing: a rigid body, a soft solid (particles and tets), cloth (particles,
  distance and bending elements), a rod (particles and distance elements).
- **Representation:** within a kind, the simulated geometry: a box or a hull for a rigid body, a tet mesh of a given
  resolution for a solid.
- **Resolve:** turn a material, plus explicit options, into the exact options a World call takes today.
- **Combine rule:** how two touching materials' coefficients make the pair's coefficient.
- **Calibration test:** a scene with an analytic or industry-standard answer that a preset must reproduce within a
  stated tolerance.

## 1. What exists today, checked against the code

### 1.1 Every per-object physical property the library accepts

| Kind | Property | Option and place | Units | Default | Settable after creation |
|---|---|---|---|---|---|
| Rigid | Density | `BodyOptions.density`, `src/lib/world.ts:543`; `DEFAULTS`, `:850`; read at `:1079` | kg/m³ ("a 1 m cube of density 1 weighs 1 kg") | **1** | No (`readonly density`, `:1035`) |
| Rigid | Mass override | `BodyOptions.massProperties`, `:541` | kg and kg·m² | from density and shape | No |
| Rigid | Friction | `BodyOptions.friction`, `:544`; default `:850`, `:1080` | dimensionless μ, one value | 0.5 | No (`readonly friction`, `:1037`) |
| Rigid | Gravity scale | `BodyOptions.gravityScale`, `:564` | dimensionless, [−1000, 1000] | 1 | Yes (`Body.setGravityScale`, `:1152`) |
| Rigid | Velocity damping | `BodyOptions.damping`, `:572`; `DampingOptions`, `src/lib/world-validation.ts:157` | 1/s, `v ← v·exp(−rate·dt)` | 0, 0 | Yes (`Body.setDamping`, `:1167`) |
| Rigid | Sleep | `WorldOptions.sleep`, `:489` (thresholds world-wide); `Body.allowSleep`, `:1199` | m/s, rad/s, s | off | World: no; body opt-out: yes |
| Compound part | Density, friction | `CompoundPart.density` / `.friction`, `src/lib/compound.ts:42`, `:44`; defaults `:302-303`, `:431-432` | as rigid | the compound's, else 1 and 0.5 | No |
| Static mesh, heightfield | Friction | `src/lib/static-mesh.ts:26`, `src/lib/heightfield.ts:25` | μ | 0.5 | No |
| Cooked collider | Density, friction | `colliderBody`'s `options.density`, `src/cook/collider.ts:342-344`; sidecar part fields, `src/cook/sidecar.ts:69-72` | kg/m³ applied to unit-density mass | 1, 0.5 | n/a (plain data) |
| Particles | Mass | `ParticleOptions.masses` / `.mass`, `src/lib/particles.ts:14`, `:16` | kg per particle (0 pins) | 1 | No |
| Particles | Friction | `ParticleOptions.friction`, `particles.ts:20` | μ | 0.5 | Yes (`ParticleSet.friction`, `:240`), per set |
| Particles | Velocity damping | `ParticleOptions.damping`, `particles.ts:33` | 1/s (a body's linear rate) | 0 | Yes |
| Distance element | Stiffness | `DistanceOptions.stiffness`, `particles.ts:41` | **N/m per element**, or `'hard'` | required | No |
| Distance element | Strain limit, damping | `particles.ts:55`, `:66` | fraction of rest; **β in s** (Rayleigh) | 0, 0 | No |
| Bending element | Stiffness, damping | `BendingOptions`, `particles.ts:75`, `:82` | k in N·m (Bergou et al. quadratic bending); β in s | required, 0 | No |
| Aero element | Drag | `AeroOptions.drag`, `particles.ts:97` | scale on the World's ½ρC_d | 1 | No |
| Tets | Young's modulus, Poisson's ratio | `TetOptions.youngs`, `.poisson`, `particles.ts:102`, `:104` | Pa; ν in [0, 0.5) | required | Yes (`TetElements.setMaterial`, `:550`) |
| Tets | Strain-rate damping | `TetOptions.damping`, `particles.ts:127` | β in s (Kelvin–Voigt) | 0 | Yes |
| Tets | **Density** | none: masses are the particle set's (`World.addTets` doc, `world.ts:3800-3806`) | — | — | — |
| Cloth | Areal density or mass | `ClothOptions.density`, `.massPerVertex`, `src/lib/cloth.ts:46`, `:48` | **kg/m²**; kg | **1 kg/m²** | No |
| Cloth | Stretch, strain limit | `cloth.ts:50`, `:59` | **N/m per edge** or `'hard'`; fraction | 2e4, 0 | No |
| Cloth | Cross-spring bend, quadratic bending | `cloth.ts:65`, `:74` | N/m; N·m | 0, 0 | No |
| Cloth | Damping, aero, thickness, friction | `cloth.ts:83`, `:91`, `:121`, `:123` | β in s; drag scale; m; μ | 0, none, `'auto'` (half the median edge), the particle default | No (`repaint` rewrites painted stiffness) |
| Cloth | Painted per vertex | `ClothPaintOptions`, `cloth.ts:22-29`: `stiffness`, `pin`, `mass` | scales | 1, 0, 1 | `Cloth.repaint` |
| Rods | — | **no rod API**: ropes are particles plus distance elements ([RODS_DESIGN](RODS_DESIGN.md) decision 1) | — | — | — |
| Joint | Break | `JointOptions.breakForce`, `world.ts:694`; `breakOnPull`; `breakTorque`, `:750` | breakForce: **"angular force"**, torque over a torque arm that depends on body size; with `breakOnPull`: N; `breakTorque`: N·m | never | No |
| Joint | Yield (plastic) | `yieldForce`, `:729`; `yieldTorque`, `:757`; `breakBend`, `:739`; World `joints.hardening`, `:194` | as break; rad; 1/rad | never | No |
| Spring | Stiffness | `SpringOptions.stiffness`, `:824` | N/m | required | No |
| Hinge motor | Servo stiffness, damping | `HingePositionMotor`, `world.ts` (motor interfaces) | N·m/rad, N·m·s/rad | hard | `Joint.setMotor` |
| SDF body | Density, friction | the body's own (`SdfBodyBinding`, `world.ts:66`, binds a `Body`) | as rigid | as rigid | as rigid |

The scene spec already has a placeholder: `materials?: MaterialSpec[]`, `{ name, params: Record<string, number> }`
(`src/scene/spec.ts:411-416`, `:510`), "named numbers for the energy elements of later phases. Nothing reads them yet"
([SCENE_SPEC](SCENE_SPEC.md) §"Version 2"). `World.load` refuses a spec that has them
(`src/scene/world3d.ts:239`). Tets are not in the spec at all (`'tet'` is in `LATER_ELEMENTS`, `spec.ts:409`).

### 1.2 Where it is missing or inconsistent

| Topic | Finding |
|---|---|
| **Density scale** | Rigid bodies default to 1 kg/m³, a thousandth of water. The jelly pour uses 1,000 kg/m³ (`examples/jelly-pour-scene.ts:17`); cloth defaults to 1 kg/m², about seven times a cotton shirt. three-destruction's presets are in t/m³ (`presets.ts`, "the demo's unit") but are fed to the solver as if kg/m³ (§5.3). A preset table in true SI units therefore makes bodies 1,000 times heavier than today's defaults. That is harmless in a scene of one scale; mixed with default-density bodies it is a 1,000:1 mass ratio, and every force threshold (joint breaks, destruction's `strength` in N) scales with it |
| **Tet mass** | No density at all: the caller computes particle masses (a quarter of each tet's mass per corner is "the usual choice", `world.ts:3804`). The jelly pour does this itself |
| **Friction model** | One coefficient. No separate static and dynamic coefficients (the paper's static/dynamic switch is not in either demo, [PLAN](PLAN.md) §1), no rolling or spinning friction, no anisotropy |
| **Friction combine** | Geometric mean, hard-coded on every contact path: `wgsl-collision.ts:919`, `wgsl-geometry.ts:210` and `:616`, `wgsl-geometry-poly.ts:142`, `wgsl-compound.ts:231` (part against body: `sqrt(C.friction · body)`), `wgsl-sdf-bridge.ts:100`; the CPU reference `src/avbd3d/ref/manifold.ts:140`. Not configurable |
| **Mutability** | `Body.friction` and `Body.density` are read-only after creation; `ParticleSet.friction` and `TetElements.setMaterial` are live |
| **Three meanings of "damping"** | A body's or particle set's `damping` is a velocity decay rate in 1/s that damps every motion; a distance, bending or tet element's `damping` is a Rayleigh or Kelvin–Voigt β in seconds that damps only its own strain rate (`particles.ts:24-33` says so). One word, two units, two physical meanings |
| **Resolution dependence** | Tet E and ν are true material constants. Cloth `stretch` (N/m per edge) behaves as a sheet property on a uniform triangulation (§3.6), not on an irregular one. Rope distance stiffness (N/m per segment) is not: halving the segment length should double it (k = EA/l) |
| **Break thresholds** | `breakForce` and `yieldForce` are in "angular force", torque over a torque arm set by the bodies' sizes, so one number is a different torque on bigger bodies (`world.ts:740-750`). `breakTorque` and `yieldTorque` (N·m) fixed that for fixed joints. Neither is a material property: a material's strength is a stress, and the joint's capacity is that stress times a connection area, which is what three-destruction computes (§5) |
| **Plasticity** | Plastic fixed joints only (`yieldForce`, `breakBend`, `hardening`). No plastic tets or cloth |
| **Tearing** | Joints break. Distance, bending and tet elements never do: no cloth tearing, no soft-body tearing |
| **Pressure, volume** | None for cloth (no closed-shell pressure constraint). Tets preserve volume through the energy's λ |
| **Sleep thresholds** | World-wide (`SleepParams`), plus a per-body opt-out. Not per material |
| **Painted values** | Cloth: stiffness, pin and mass (`cloth.ts:22-29`). Tets: none yet ([SOFT_BODY_DESIGN](SOFT_BODY_DESIGN.md) §8 item 4 plans per-tet μ and λ from painted particles). Particle friction is written per slot by `setParticleFriction(offset, count, friction)` (`world.ts:3917`), so storage would allow per-particle friction; the API takes one value per set |
| **Restitution** | None. `grep -i restitution src/lib` finds nothing; three-destruction documents "no restitution" (`packages/destruction/src/avbd/index.ts:639`) |

### 1.3 Restitution in AVBD: what has been tried, and how it could work

**What the repository has measured.** [RESTITUTION_DESIGN](RESTITUTION_DESIGN.md) compares four methods against the
source (§4). It rejected a velocity pass after `updateVelocities` (method A) on architecture: a second coloured sweep
writing bodies from pairs, and no field holding the pre-step velocity once it is overwritten. It rejected a bias
inside `evalContact` (B) because the `solve` layout is at its eight storage buffers. It tested the candidate C (lower
the normal row's step-start term `c0x` so the row asks for a separation of `e·|v_n⁻|·dt`) in an isolated 2D CPU
experiment. Result (§13): the impact ratio `v⁺/|v⁻|` met `e` (for example 0.4999999914 at e = 0.5), but the first
apex was 6.9% to 8.9% below `e²h` on the 3D-like parameter set, failing the original 5% height gate. A follow-up (§16)
showed that the reference's opt-in `stiffnessRescale` removes a post-impact velocity residual, but every arm still
failed the height gate. Its own conclusion: "a further method proposal must address finite-step contact/position
handling before native restitution".

**How other position-level solvers do it.**

- **XPBD for rigid bodies (Müller, Macklin, Chentanez, Jeschke, Kim 2020, "Detailed Rigid Body Simulation with
  Extended Position Based Dynamics"):** positions are solved first; velocities are derived from them; then a velocity
  pass applies restitution per contact from the normal velocity *before* the position solve, `v̄_n`:
  `Δv = n(−v_n + min(−e·v̄_n, 0))` (their Eq. 34), with `e = 0` when `|v_n| ≤ 2|g|h` "to avoid jittering".
- **Box2D v3:** the step runs integrate velocities, warm start, solve, integrate positions, relax, **restitution**,
  store impulses (`src/solver.c`). The restitution pass is armed only for contacts whose pre-solve relative normal
  velocity was below `−restitutionThreshold` and that carried a compressive impulse, and it is built so that it gains
  no energy (`src/contact_solver.c`). Its documentation mixes restitution by max and friction by square root.
- **PhysX, Jolt, Rapier, Bullet** solve velocities with impulses, where restitution is a velocity target on the normal
  row, again gated by a speed: PhysX `bounceThresholdVelocity` ("a contact with a relative velocity below this will
  not bounce"), Jolt `mMinVelocityForRestitution` (1 m/s), Unreal's project `BounceThresholdVelocity`.
- **AVBD (Giles, Diaz, Yuksel 2025):** the paper does not mention restitution; the reference demo's velocity is BDF1,
  `(x − x⁻)/dt`, with no restitution pass, and it combines friction as `sqrt(fA·fB)` (`avbd-demo2d`
  `source/manifold.cpp`), which is where this repository's geometric mean comes from.

**What that means here.** Every engine above applies restitution at the velocity level after positions are settled,
with a threshold. AVBD's velocities are derived exactly as XPBD's are, so an XPBD-style post-pass is the
natural fit and sidesteps the measured failure (the position-target method loses height through the step's position
handling, which a velocity pass does not touch). What it needs, from RESTITUTION_DESIGN §2 and §5:

1. **The pre-step normal velocity per contact.** `bodies[i].vel` holds the step-start velocity until
   `updateVelocities` overwrites it; the `Contact` record (16 words) has no spare field. Options: a pass before
   `updateVelocities` writing `v_n⁻` into a new per-contact array (a new storage binding for that pass only, not for
   `solve`), or recomputing it from a copy of step-start velocities kept per body (`bodyAux.w` is the one free lane,
   which RESTITUTION_DESIGN §5 reserves for `e`).
2. **A velocity pass that sums contact impulses per body without float atomics.** The primal already gathers over
   each body's CSR adjacency per colour. A velocity "primal" over the same adjacency, Jacobi within a colour, one to
   three sweeps, is the same shape. It must not change positions, so the next step's inertial target carries the
   bounce.
3. **The same gates** as RESTITUTION_DESIGN §7: exact zero mode (no pass encoded when every `e` is 0), quiet resting
   stacks, the 5% height gate, no energy gain, coupled and oblique cases.

That is a solver feature under G2 with its own experiment first (CPU reference, then GPU), not a material-contract
slice. **The contract carries `restitution` and its combine rule from the first slice so that assets, presets and
glTF round-trips do not change when G2 lands; the World does not act on it until then (decision 2).**

## 2. What high-end engines offer

Public documentation only; URLs in Sources. "Engine" below means the default physics of that product.

| Feature | Unreal Chaos | Houdini (Vellum, RBD/Bullet) | PhysX 5 | Jolt | Rapier | Bullet | three-avbd today |
|---|---|---|---|---|---|---|---|
| Where materials live | `UPhysicalMaterial` asset | Point and constraint attributes, set by Configure and Constraint SOPs; RBD Material Fracture and RBD Configure presets | `PxMaterial`, per shape | Friction and restitution on the body (`PhysicsMaterial` is only a tag) | Per collider | Per collision object | Per body option |
| Friction | `Friction`; `StaticFriction` (experimental) | Vellum `friction`, `dynamicfriction` point scales; RBD `friction`, dynamic friction scale | Static and dynamic | One (default 0.2) | One (default 0.5) | One (default 0.5) | One (default 0.5) |
| Friction combine | Average, min, multiply, max; project default Average; per-material override flag | Vellum: point scales multiplied with the other object's | Average, min, multiply, max; default Average; the pair takes the higher-ranked mode | Geometric mean by default; replaceable function | Average (default), min, multiply, max, clamped sum, geometric mean; higher-ranked rule wins | Multiply | **Geometric mean, fixed** |
| Restitution and combine | `Restitution`, same modes; project `BounceThresholdVelocity` | RBD `bounce`, multiplied with the other object's; "bounce forward" for tangential | Restitution, same modes; `bounceThresholdVelocity`; negative restitution = compliant contact | Max by default; `mMinVelocityForRestitution` 1 m/s | Same rules as friction | Multiply | **None** |
| Density | `Density` (g/cm³) and `RaiseMassToPower` (big objects behave "more like shells") | `density` (kg/m³) | Mass from shape density | From shape density | Density per collider (default 1) | Mass given | kg/m³ per body or part (default 1) |
| Rolling, spinning, anisotropic friction | Not found | Not documented for RBD | Not checked | No | No | Rolling, spinning, anisotropic | No |
| Sleep thresholds | Per material (linear, angular, counter) | Per object | Per actor (mass-normalised energy) | Global (0.03 m/s, 0.5 s) | Per body | Per body | World-wide, per-body opt-out |
| Plasticity and yield | Not found | Vellum: plastic threshold, rate, hardening; RBD soft constraints with plasticity | — | — | — | — | Plastic joints only |
| Strength, tearing, breaking | `Strength`: tensile, compression, shear (MPa); Destruction's connection graph breaks by strain, optionally from material strength | Vellum break threshold and type; RBD glue strength, half-life, propagation | Breakable joints | User code | User code | Breaking impulse threshold | Joints break; elements never |
| Pressure, volume | Flesh incompressibility, inflation | Vellum pressure; tet volume | Deformable volume FEM | Soft body pressure, volume constraints | — | Soft body pressure | Tet volume (λ) |
| Painted per-vertex | Cloth: every parameter interpolates Low to High by a weight map (max distance, backstop, stretch, bend, anim drive, drag, lift) | Point and constraint attribute overrides (`stiffness`, `friction`, `pscale`, `breakthreshold`, ...) | — | Per-vertex inverse mass, per-constraint compliance | — | — | Cloth: stiffness, pin, mass |
| Soft-body meshing | Flesh: iso-surface stuffing, TetWild, a radial method | Tetrahedral softbody tool: polyreduce, remesh, tetrahedralize; TetConform, TetEmbed | Conforming tets for collision, **voxel tets for simulation** | From tets or a surface | — | Tetgen-style input | `latticeTets` (box only) |

Unverified cells: which mode wins in Unreal when two materials both override and disagree; PhysX rolling and
anisotropic friction; Unreal Flesh "stiffness" being Young's modulus.

What the table says for this repository:

1. **A material is a named bundle of per-kind numbers**, everywhere. Unreal puts it on an asset, Houdini in
   attributes, PhysX and Rapier on shapes. A bundle assigned by name is the common denominator.
2. **Combine rules are an enum and a precedence.** PhysX, Unreal, Rapier and the glTF drafts share average, min,
   multiply and max; PhysX and Rapier take the higher-ranked rule when two materials disagree. Jolt's defaults are a
   geometric mean for friction and max for restitution, Box2D's the same, Bullet's a product. Ours is a fixed
   geometric mean, as the AVBD demo's.
3. **Static versus dynamic friction** is in PhysX (and experimental in Unreal), not in Jolt, Rapier or Bullet. It is a
   solver change here (the cone bound switches on the stick state), so it belongs in a later slice.
4. **Painted attributes override the material per point.** Houdini scales the setting by a point attribute; Unreal's
   cloth interpolates each parameter between a Low and a High value by a weight map. Either way the material sets the
   default and the paint varies it.
5. **Thresholds belong with restitution:** every engine with restitution gates it below a speed.
6. **PhysX simulates soft bodies on voxel tets**, with a conforming tet mesh only for collision. That supports the
   voxel path of §4.1 as a deliberate choice, not only a licence workaround.

## 3. The proposed contract

### 3.1 The type

Plain data: numbers, strings, nested objects and arrays, no classes, no functions, no typed arrays, so that it is a
JSON document as it stands and can be mirrored by a library that cannot import three-avbd (§5.2). SI units
throughout; every field optional except the format tag.

```ts
/** A physics material (three-avbd/materials). JSON-compatible; SI units. */
export interface PhysicsMaterial {
  format: 'three-avbd-material';
  version: 1;
  /** A preset id ('rubber') or a label. Not semantic: two materials with different names and equal fields behave alike. */
  name?: string;
  /** Another material this one starts from: a preset id. Fields given here replace the base's (§3.4). */
  base?: string;

  // Common to every kind
  /** kg/m³ for solids and rigid bodies. Cloth and rods state theirs per area and per length (their blocks). */
  density?: number;
  /** Coulomb μ. A number is both; { static, dynamic } is stored, and the dynamic value is used until the solver has a static/dynamic switch. */
  friction?: number | { static: number; dynamic: number };
  /** Coefficient of restitution, 0 to 1. Carried, validated and round-tripped; not acted on until G2 passes (decision 2). */
  restitution?: number;
  frictionCombine?: CombineRule;
  restitutionCombine?: CombineRule;
  /** Velocity decay rates, 1/s (BodyOptions.damping; particles take `linear`). Not element damping: see the blocks' `strainDamping`. */
  damping?: { linear?: number; angular?: number };

  // One block per kind; a material may carry several (the same name serves a rigid crate and a soft one)
  rigid?: RigidMaterial;
  solid?: SolidMaterial;
  cloth?: ClothMaterial;
  rod?: RodMaterial;

  /** Namespaced blocks owned by other libraries ('three-destruction'). Preserved verbatim through every round trip; never read by three-avbd. */
  extensions?: Record<string, JsonValue>;
}

export type CombineRule = 'geometric' | 'average' | 'min' | 'multiply' | 'max';

export interface RigidMaterial {
  /** A hollow model of this wall thickness (m): mass from its surface area, not its volume (a bottle, a barrel). Cooking only (§4). */
  shell?: number;
  /** Reserved for the solver features that would read them; validated, stored, ignored until then. */
  rollingFriction?: number;
  spinningFriction?: number;
}

export interface SolidMaterial {
  /** Young's modulus, Pa. */
  youngs: number;
  /** Poisson's ratio, [0, 0.5). */
  poisson: number;
  /** Kelvin–Voigt strain-rate damping β, s (TetOptions.damping). */
  strainDamping?: number;
  /** Reserved (no solver support yet): plastic yield strain, flow rate, hardening; tearing strain. */
  plasticity?: { yield: number; rate: number; hardening?: number };
  tear?: number;
}

export interface ClothMaterial {
  /** kg/m². */
  arealDensity: number;
  /** In-plane stretch modulus, N/m (a sheet property, independent of the mesh), or 'hard'. */
  stretch: number | 'hard';
  /** Strain limit, a fraction of rest length (DistanceOptions.strainLimit). */
  strainLimit?: number;
  /** Bending rigidity, N·m (BendingOptions.stiffness; a sheet property). */
  bending?: number;
  /** Rayleigh β on stretch and bend, s. */
  strainDamping?: number;
  /** Collision thickness, m. Absent: the cloth default (half the median edge). */
  thickness?: number;
  /** Scale on the wind's ½ρC_d. */
  drag?: number;
  /** Reserved: tearing strain; closed-shell pressure, Pa. */
  tear?: number;
  pressure?: number;
}

export interface RodMaterial {
  /** kg/m. */
  linearDensity: number;
  /** Axial stiffness EA, N, or 'hard'. A segment of rest length l gets k = EA/l (N/m). */
  axial: number | 'hard';
  strainLimit?: number;
  /** Bending rigidity EI, N·m². Reserved until a rod bending element exists (RODS_DESIGN decision 2). */
  bending?: number;
  /** Collision radius, m. */
  radius?: number;
  strainDamping?: number;
}
```

Notes on choices:

- **`strainDamping` is a new name, not a new feature.** It resolves to the existing element `damping` options.
  Naming it differently in the contract ends the 1/s-versus-seconds ambiguity of §1.2 for authors without renaming
  any World option.
- **Reserved fields are validated and kept, never silently used.** A material that sets a reserved field to a
  non-default value resolves with a note in its report (`resolveMaterial(...).notes`), so an author sees that
  `rollingFriction` does nothing yet. The World does not throw: a glTF from an engine with rolling friction should
  still load.
- **No `kind` on the material.** The kind is a property of the thing, chosen by the call (`addBox`, `addCloth`) or,
  when cooking, by `cookBody`'s rule (§4.1). The same `'rubber'` serves a rigid ball and a soft one.
- **No joint strength in the common block.** A connection's capacity is a stress times an area, and the area is the
  connection's, not the material's. Fracture-driven bonds are three-destruction's (§5); a later `bond` block for glue
  networks built by three-avbd can be added under the same version rule.

### 3.2 Presets

Values are proposals in SI units, chosen within the ranges of the public tables cited in Sources, and **provisional
until each preset's calibration test has run at the library's default step** (1/60 s, 10 iterations; the jelly pour's
1/120 s where stated). Restitution values are carried but inert (§1.3).

**Rigid** (each preset also usable as a solid's surface: friction and density apply to any kind):

| Preset | Density (kg/m³) | μ | e (inert) | Notes |
|---|---:|---:|---:|---|
| `rubber` | 1,100 | 0.9 | 0.8 | Grippy; the bounce test is pending G2 |
| `steel` | 7,820 | 0.5 | 0.5 | Dry steel on steel: μs 0.5–0.8, μk 0.42 |
| `aluminium` | 2,700 | 0.45 | 0.5 | |
| `wood` | 700 | 0.4 | 0.45 | Oak-like; `pine` 500 |
| `concrete` | 2,400 | 0.6 | 0.2 | Also the default ground in calibration scenes |
| `stone` | 2,600 | 0.6 | 0.2 | |
| `brick` | 1,800 | 0.6 | 0.2 | |
| `glass` | 2,500 | 0.5 | 0.6 | |
| `ceramic` | 2,300 | 0.5 | 0.5 | |
| `plastic` | 1,050 | 0.35 | 0.5 | ABS-like |
| `ice` | 917 | 0.03 | 0.1 | Ice on ice at 0 °C: μs 0.1, μk 0.02; the slide test is the point of it |
| `foam` | 30 | 0.7 | 0.1 | Rigid foam; a light-object mass-ratio test |
| `default` | 1 | 0.5 | 0 | **Exactly today's defaults**, so `material: 'default'` changes nothing |

Densities and coefficients are inside the Engineering ToolBox ranges (Sources): rubber 1,100 to 1,200 kg/m³, oak 600
to 900, glass 2,400 to 2,800, dense concrete 2,000 to 2,400; rubber on dry concrete μ 0.6 to 0.85 (the geometric mean
of 0.9 and 0.6 is 0.73), wood on wood 0.25 to 0.5. A single μ per material cannot reproduce a pair table (clean glass
on glass is 0.9 to 1.0 static and 0.4 kinetic), and one μ serves both sticking and sliding until static friction
exists. The presets are chosen so that the default combine rule gives a pair value inside the table's range for the
common pairs against `concrete`, and the calibration test measures exactly those pairs. Restitution has no comparable
public table; its values are placeholders until G2 can test them.

**Solid** (tets):

| Preset | Density | E (Pa) | ν | β (s) | Basis |
|---|---:|---:|---:|---:|---|
| `jelly` | 1,000 | 1e5 | 0.3 | 0.002 | The jelly pour's measured values (`examples/jelly-pour-scene.ts:17`), stiffer than a 10% gelatin phantom (10 to 40 kPa) |
| `soft-jelly` | 1,000 | 1e4 | 0.3 | 0.002 | Gelatin-like (10 to 40 kPa); admitted only if its sag test passes at 1/120 s |
| `rubber-soft` | 1,100 | 1e6 | 0.45 | 0.001 | Silicones measure 0.07 to 1.5 MPa (Ecoflex 00-30 to Sylgard 184); stability at 1/60 s unmeasured |
| `flesh` | 1,050 | 3e4 | 0.45 | 0.005 | Rough soft-tissue order of magnitude |

**Cloth** (bending rigidity from the Peirce cantilever relation `G = W·c³`, W the weight per area, c the bending
length; the bending lengths are illustrative and the test sets them):

| Preset | kg/m² | Bending length c (m) | Bending G (N·m) | Strain limit | Stretch |
|---|---:|---:|---:|---:|---|
| `silk` | 0.05 | 0.01 | 4.9e-7 | 0.01 | `'hard'`-like: 2e4 N/m with the limit |
| `cotton` | 0.15 | 0.02 | 1.2e-5 | 0.02 | as silk |
| `jersey` | 0.18 | 0.015 | 6.0e-6 | 0.15 | knit: soft, stretchy |
| `denim` | 0.40 | 0.04 | 2.5e-4 | 0.01 | |
| `leather` | 1.0 | 0.08 | 5.0e-3 | 0.03 | |
| `canvas` | 0.35 | 0.05 | 4.3e-4 | 0.01 | sails, flags |

Stretch is limited first by the strain limit, because a ramped stiff element does not reach its stiffness at rest
(DEFORMABLES_DESIGN §3.3 note: the ramp balances the warm-start decay well below `k*`). The presets state the
strain limit as the property and keep `stretch` at today's 2e4 N/m. Calibration measures strain, not modulus.

**Rod:**

| Preset | kg/m | Axial | Strain limit | Radius (m) |
|---|---:|---|---:|---:|
| `rope` | 0.07 | `'hard'` | 0.02 | 0.005 |
| `chain-light` | 0.5 | `'hard'` | 0.005 | 0.01 |
| `cable` | 0.25 | `'hard'` | 0.002 | 0.004 |
| `hair` | 5e-6 | `'hard'` | 0.01 | 5e-5 |

The rod presets do not set `bending`: there is no rod bending element yet (RODS_DESIGN decisions 2 to 4).

### 3.3 Calibration tests: each preset proves its name

Every preset is accepted only with a test that measures what its name claims, against an analytic or industry
answer, at the stated step. **Tolerances are fixed before the first run**, from the existing suites' measured
errors where they exist, and a preset that fails is changed or dropped, never the tolerance (this repository's rule
for G2 and for every bake-off).

| Preset group | Test | Answer it must reproduce | Proposed tolerance |
|---|---|---|---|
| All | Mass | `addBox` of the preset: mass = ρ·V | exact as f32 (resolution is arithmetic) |
| All | Sugar identity | A World built with the material against the same World with hand-written options | **poses bit-identical over 600 steps** |
| Rigid | Stick angle | A box on a tilting ramp of `concrete` stays below `tan θ = μ_pair` and slides above | onset within ±1° of `atan μ_pair` |
| Rigid | Slide distance | A box launched at v₀ on flat `concrete` stops at `d = v₀²/(2 μ_pair g)` | ±5%, or the existing friction suite's measured envelope if wider; stated before the run |
| Rigid | Mass scale | The same scene at density 1 and at the preset's density, gravity unchanged | trajectories equal within the f32 envelope, or the difference recorded as a finding (penalty floors and `PENALTY_MIN = 1` are absolute, `layout.ts:598`) |
| Rigid, restitution | Bounce | First apex `H = e²h` | 5% (G2's gate). **Pending G2**: registered, skipped with its reason |
| Solid | Self-weight sag | A cube of side L resting on `concrete`: top settles by `ρ g L² / (2E)` (1D column, Poisson ignored) | ±15%, Poisson and base friction stated as the reason |
| Solid | Uniaxial stretch | A bar pulled by a known force: axial strain `σ/E`, lateral strain `−ν σ/E` at small strain | ±5% axial, ±10% lateral |
| Solid | Settling | Released from 2% stretch, amplitude decays to 1/e within the time β predicts | ±20% |
| Cloth | Hang strain | A 1 m square hung by its top edge: largest edge strain ≤ strain limit | measured strain ≤ ε + the envelope found in FINDINGS for D3-2 |
| Cloth | Peirce cantilever | A 2.5 cm strip pushed over an edge: overhang at which the tip line reaches 41.5° below horizontal is `2c` | ±15% |
| Cloth | Drop and drape | A square dropped on a sphere: no element past the limit, at rest within 3 s | qualitative gate plus the strain bound |
| Rod | Stretch under load | A rope of length L holding mass m: elongation ≤ strain limit; with finite `axial`, `mgL/EA` | ≤ ε; ±10% for finite EA |
| Rod | Catenary | A rope hung between two points: sag against the catenary of its length | ±5% of span |

The GPU tests run headless on Dawn (`tests-gpu/`), as every World test does, and skip (never pass) without an
adapter. They run on the M4 Max; nothing here is a claim for the M1 or the GTX 1080.

### 3.4 Merge order and combine rules

**Merge order** (the same as three-destruction's `withMaterial`, so authors see one rule in both libraries):

1. Library defaults (today's: density 1, friction 0.5, and so on).
2. The base preset, if `base` names one.
3. The material's own fields, deep-merged per block.
4. Painted per-vertex values, for kinds that take them (§3.5).
5. **Explicit options on the World call, which always win.** `addBox({ material: 'rubber', friction: 0.2 })` has
   friction 0.2.

**Combine rules.** Today the solver multiplies and takes the square root on every path (§1.2). The proposal:

- **v0.5: `'geometric'` only**, named, and the default. A material asking for another rule resolves with a note.
  Behaviour unchanged.
- **Later (v0.6, its own slice): one World-level rule** (`WorldOptions.frictionCombine`), compiled as a variant of
  the manifold write: the `sqrt(a·b)` expression at the six sites above becomes the rule's. The default stays
  `'geometric'` and compiles the same text, so every existing World is byte-identical. A shader-free `'multiply'`
  exists (store μ² per body, and the geometric mean of μ² values is the product) but it changes what `pos.w` holds,
  which readers of the body record would see; not recommended.
- **Per-material rules with precedence** (PhysX and Rapier take the higher-ranked rule of the pair) need the
  rule packed per body, and there is no free body lane apart from `bodyAux.w`, which G2 has reserved. Deferred until
  a demo needs two rules at once.
- Restitution's rule rides with G2 (RESTITUTION_DESIGN §6 proposes `'average'` default with a world-level rule).

### 3.5 Painted per-vertex overrides

Generalise what cloth has (`ClothPaintOptions`, `cloth.ts:22-29`) and what SOFT_BODY_DESIGN §8 item 4 plans for
tets, with Houdini's rule: the material sets the default, a painted attribute scales it per vertex, and an element
takes the mean of its corners (DEFORMABLES_DESIGN §3.3, "resolved when elements are built"; no material table is
bound in the solve).

| Kind | Paintable (scales on the material's value) | Storage today |
|---|---|---|
| Cloth | `stiffness` (stretch and bending), `mass`, `pin`; new: `friction` | Stiffness bucketed into at most 16 levels (each a `DistanceConstraints`; `ClothOptions.stiffnessLevels`, `cloth.ts:136`); friction per particle slot exists (`setParticleFriction` writes per slot) |
| Solid | `stiffness` (scales E), `damping`; ν not paintable at first | Each tet record holds its own μ and λ; `repaint` rewrites them |
| Rod | `stiffness`, `mass` | per element |
| Rigid | none per vertex: per-part density and friction on compounds is the rigid equivalent (`compound.ts:42-44`) | per child |

The source of a paint is what cloth takes today: a one-component geometry attribute by name, or one number per
render vertex. glTF carries such attributes as custom vertex attributes (`_STIFFNESS`), which `GLTFLoader` reads into
the geometry.

### 3.6 How it maps to today's options, without breaking them

The material is sugar: a set of pure functions turn a material into the options each World call already takes, and
the World calls do not change in the first slice.

| Material field | Becomes | Where |
|---|---|---|
| `density` | `BodyOptions.density`, `CompoundPart.density`, `colliderBody`'s density | `world.ts:543`, `compound.ts:42`, `collider.ts:342` |
| `density` (solid) | Particle masses: each tet's ρ·V₀ split a quarter per corner (a new helper; the World does not compute tet masses) | `ParticleOptions.masses`, `particles.ts:14` |
| `friction` | Every `friction` option: body, part, static mesh, heightfield, particles, cloth | §1.1 |
| `damping` | `BodyOptions.damping`; `ParticleOptions.damping` (linear only) | `world.ts:572`, `particles.ts:33` |
| `solid.youngs`, `.poisson`, `.strainDamping` | `TetOptions.youngs`, `.poisson`, `.damping` | `particles.ts:102-127` |
| `cloth.arealDensity` | `ClothOptions.density` | `cloth.ts:46` |
| `cloth.stretch` (N/m, sheet) | `ClothOptions.stretch` (N/m, per edge): `k_edge = (√3/2)·Y` on a uniform triangulation (a triangular spring lattice of constant k has 2D modulus `2k/√3`); on an irregular mesh the cotangent-weighted form, checked by the hang test | `cloth.ts:50` |
| `cloth.bending` | `ClothOptions.bending` (already N·m, Bergou's discrete energy) | `cloth.ts:74` |
| `cloth.strainLimit`, `.strainDamping`, `.thickness`, `.drag` | `strainLimit`, `damping`, `thickness`, `aero: { drag }` | `cloth.ts:59-121` |
| `rod.linearDensity` | Particle masses: ρ_l times half the adjacent segments' lengths | `particles.ts:14` |
| `rod.axial` | `DistanceOptions.stiffness = EA / l` per segment, or `'hard'` | `particles.ts:41` |
| `restitution`, reserved fields | nothing yet; a note | — |
| `extensions` | nothing; preserved | — |

**Compatibility rules.**

1. No existing option, default or behaviour changes. A World created without a material compiles and steps exactly
   as today.
2. `material: 'default'` resolves to today's defaults exactly.
3. "Sugar unless measured otherwise": the bit-identity test of §3.3 is the gate. If a material ever needs behaviour
   that options cannot express (a combine rule, restitution), that is a separate opt-in feature with its own gate,
   and the material only selects it.
4. Read-only stays read-only: a body's friction cannot change after creation today, so `Body.material` is a read-only
   record of what it was made with, not a live setter (live friction changes are a separate decision).

### 3.7 Place in the scene spec

The spec records **resolved physics**: every body already carries its friction, mass and inertia, every part its
density and friction (`spec.ts:91`, `:153-154`). That stays authoritative, so changing a preset table never changes
what a saved scene does.

Proposal: the material becomes **provenance**, under the spec's existing rule that only specs using a feature take the
new version (the rule `SCENE_SPEC_VERSION_WORLD` follows, `spec.ts:25-31`):

- `materials` (the version 2 placeholder, `spec.ts:411-416`) gains an optional `material: PhysicsMaterial` beside
  `params`. Nothing reads the placeholder today and every loader refuses it (`world3d.ts:239`, SCENE_SPEC §"Version
  2"), so extending it breaks no readable spec. `World.load` stops refusing `materials` when they carry only this.
- Bodies, particle sets and elements gain an optional `material: number` index into `materials`: which material the
  resolved values came from, for `describe`, editors and glTF export. Loaders ignore it for physics.
- `World.describe` writes the tag only for things made with a material, so every other spec keeps its bytes and hash.

The alternative, material-authoritative specs (store only the material and resolve at load), is smaller on disk but
makes a scene's behaviour depend on the library's preset table. Not recommended (decision 4).

### 3.8 glTF carriage

`GLTFLoader` copies a node's `extras` into `object.userData`, and three-destruction already reads
`userData.destructible.material` by name. Proposal, on any node or mesh:

```jsonc
"extras": {
  "physics": {
    "format": "three-avbd-material", "version": 1,
    "material": "rubber",                          // a preset id, or a full PhysicsMaterial object
    "overrides": { "friction": 0.7 },              // optional, merged as step 3 of §3.4
    "kind": "solid",                               // optional, for cookBody (§4.1)
    "budget": { "particles": 2000 },               // optional, for cookBody
    "collider": true                               // the MESH_INGEST_DESIGN §3 authored-collider flag
  },
  "destructible": { "material": "oak" }            // three-destruction's, unchanged
}
```

- A helper `physicsFromUserData(object)` reads and validates it; nothing is read implicitly by the World.
- When both blocks name a material, `physics` wins for physical fields and `destructible` for fracture fields.
- **KHR_physics_rigid_bodies** (Khronos review draft, with its shapes now in `KHR_collision_shapes`) has its own
  material: `staticFriction`, `dynamicFriction`, `restitution`, `frictionCombine` and `restitutionCombine` (average,
  minimum, maximum, multiply, with that precedence). `OMI_physics_body` has the same five fields. A reader that maps
  either onto `PhysicsMaterial` is a straightforward table once they settle; both are a subset of this contract.
- Painted values ride as custom vertex attributes (§3.5).

## 4. Material-driven cooking

### 4.1 How a material and a budget pick the representation

```ts
import { cookBody } from 'three-avbd/cook';

const plan = cookBody(source, { material: 'jelly', budget: { particles: 2000 } });
plan.kind;    // 'solid': the material has a solid block and the call asked for a deformable, or the glTF said so
plan.report;  // per-kind (below)
world.add(plan, { position });   // later: sugar over addParticles + addTets, addCloth, addCollider
```

**Kind:** the call's `kind`, else glTF `extras.physics.kind`, else `'rigid'`. A material lacking the kind's block
is refused with the missing block named (a `'steel'` cloth). Automatic inference (an open sheet becomes cloth) is
not proposed: it guesses wrong on single-sided props.

**Representation, per kind:**

| Kind | Budget | Ladder (cheapest first) | What exists |
|---|---|---|---|
| Rigid, dynamic | `tolerance`, `maxParts` (≤ 16), `maxVertices` (≤ 32) | box → sphere → capsule → hull, stop at the first within tolerance (MESH_INGEST MI-2 `'auto'`); then `'parts'` (MI-4), then `'decompose'` (MI-8) | box, sphere, capsule, hull and the report are merged (`src/cook/collider.ts`); `'auto'`, parts and decompose are not |
| Rigid, static | `tolerance` (m) | triangle mesh, simplified with meshoptimizer to the error bound, borders locked (MI-7) | `cookTriangleMesh`; simplification not built |
| Rigid, concave beyond tolerance | — | report "decompose, or an SDF World"; SDF is a World mode, not a shape (MESH_INGEST §0 fact 3), so the cook never picks it per body | |
| Solid | `particles` or `cell` (m), `maxTets` | voxel lattice of the closed surface → tets (below) | `latticeTets` (box only), `tetSurface`, `TetMesh` |
| Cloth | `edge` (m) or `particles` | the render mesh as is when its edge lengths are within a ratio of the target; else a grid resampled in UV space for single-chart panels; else coarsen by decimation with the report's warning | `addCloth` takes the geometry and welds it |
| Rod | `segment` (m) or `segments` | polyline resampled at equal arc length | particles and distance elements |

**Material influence on rigid cooking** is modest and honest: density times the mesh's own volume (closed meshes,
`mass: 'mesh'`, merged), or with `rigid.shell` the area times the wall thickness for hollow props; restitution and
friction do not change the shape. The budget decides the shape.

**Solid meshing without TetGen or fTetWild.** TetGen 1.5 and later are AGPLv3, TetWild bundles GPL CGAL code, and
fTetWild is MPL-2.0 with a heavy native build; none belongs in this MIT library ([SOFT_BODY_DESIGN](SOFT_BODY_DESIGN.md) decision 5 and §8 item 5 already decided "no
tetrahedraliser dependency"). What is feasible here:

1. **Voxel path (recommended first).** Classify grid cells inside the closed surface with the generalised winding
   number. The SDF baker already has a mesh BVH and winding votes ([SDF_BAKING](SDF_BAKING.md)). Keep the cells whose
   centre is inside, split each into tets as `latticeTets` does, and weld shared corners. This is what PhysX does for its simulation mesh
   (`createVoxelTetrahedronMesh`, §2). Optionally move boundary vertices onto the surface by a bounded step, rejecting a move that inverts a tet. Embed the render mesh in the tets
   by barycentric weights (SOFT_BODY_DESIGN §8 item 1, step two). Cell size from the budget:
   `cell = (V / cells)^(1/3)`. Costs: a staircase boundary and uniform resolution. Gains: no dependency, deterministic,
   always positively oriented, colours like the lattice the jelly pour already measured.
2. **A `.node`/`.ele` reader** for meshes an author makes offline with whatever tool they choose. Running a tool on
   the author's machine links nothing into this package.
3. **Delaunay of surface and interior samples** (Bowyer–Watson with a tet-quality and inside filter, as in Müller's
   Ten Minute Physics Blender plugin, whose file carries the MIT text) is a later option: better boundaries, but slivers and non-conforming surfaces need a quality pass.
   Not proposed until the voxel path's report shows its boundary error matters.

**Cloth remeshing.** No permissive isotropic remesher is in the repository; meshoptimizer's `simplify` (MIT, already
under three.js) decimates and makes slivers, which cloth tolerates badly. pmp-library (MIT, C++) has
`uniform_remeshing` and could be built to WebAssembly for the cook script later; not proposed now. The UV-grid path covers garment panels and
flags, which are single charts; anything else is used as is with its quality reported (edge-length ratio, smallest
angle), and the render mesh is embedded in the simulated one by closest-point barycentric weights.

### 4.2 Extending `cookCollider`, the report and the sidecar

- **`cookCollider` is unchanged.** `cookBody` calls it for the rigid kind and returns its `CookedCollider` inside the
  plan. Every existing call and sidecar stays byte-identical.
- **The report gains a `material` block** (name, the hash of the resolved material, the kind, whether mass came from
  the mesh, the collider or a shell) and **per-kind blocks**: solid (cells, particles, tets, surface error against the
  mesh using the existing one-sided distances in `src/cook/report.ts`, volume ratio, smallest dihedral angle, colours
  if measured); cloth (particles, edge-length ratio, smallest angle, area ratio); rod (segments, length error).
- **The sidecar** (`three-avbd-collider`, version 1, `src/cook/sidecar.ts:16-17`) gains, in version 2 and only when
  used, an optional `material` (the resolved document and its hash) and per-entry `kind` with `tets`, `cloth` or `rod`
  blocks (MESH_INGEST §4.2 left room for `tets`). A colliders-only sidecar stays version 1, same bytes.
- **Cache key.** The sidecar stores mass at unit density (`UnitMass`, `collider.ts:48`), so density and friction are
  applied at load and do not invalidate a cook. Only what selects the representation keys the cache: kind, budget,
  `rigid.shell`, and the cook options already in the key.

## 5. Downstream: three-destruction

### 5.1 The boundary

three-destruction's lead agrees with this split (message relayed by the three-avbd lead, 2026-12-08):

| Belongs to three-avbd's `PhysicsMaterial` | Belongs to three-destruction's extension |
|---|---|
| density, friction, restitution and their combine rules, velocity damping; the `rigid`, `solid`, `cloth`, `rod` blocks | `strength`, `breakSpeed`, `toughness`, `maxDepth`, `minVolume`, `pattern`, `contact`, `jointStrength`, `cosmeticVolume`, `rebar`; looks (`rough`, `interior`, `edge`, `impact`) and `soundMaterial` |

Rule: a field goes in three-avbd's block if three-avbd's solver or cook consumes it; everything about when and how a
thing breaks, looks or sounds is the extension's. Their fields travel in `extensions['three-destruction']`, which
three-avbd validates only as JSON and preserves through glTF, sidecar and spec round trips.

### 5.2 Requirement: destruction's core stays free of any three-avbd import

**Hard requirement from three-destruction's lead:** its core `three-destruction` entry must not import three-avbd,
not even types. three-avbd is an optional peer, and the core is Node/Worker-only `three`. Two ways to meet it:

| | (A) Mirror a versioned schema in their core | (B) Keep the extension in their `/avbd` entry |
|---|---|---|
| How | three-avbd documents the JSON schema (this section and §3.1) with `format` and `version`, and publishes conformance fixtures: valid and invalid documents with the expected resolution. Destruction declares its own structurally identical types in core and runs the fixtures in its tests | Core keeps its own `MaterialPreset`; `three-destruction/avbd`, which already imports `three-avbd/advanced` (`engine.ts:3-7`), maps presets to `PhysicsMaterial` and back |
| Core can carry and validate a physical material (glTF `userData`, its Rapier adapter) | Yes | No: core sees only its own fields |
| Duplication | The type declarations (about 80 lines) | None |
| Drift risk | Caught by the fixtures and the version field; a new three-avbd version adds fixtures | None in types; the mapping is code in `/avbd` |
| three-avbd's obligation | Keep the schema stable within a version; publish fixtures | None beyond its own API |

**Recommendation: both, split by job.** (A) for the data: destruction's core carries the physical block as mirrored,
versioned, JSON-only types, so its glTF reading and its Rapier adapter see the same document. (B) for behaviour:
resolution against three-avbd's presets and validators, and the mapping onto solver options, live in
`three-destruction/avbd`. Three-avbd ships the schema as documentation plus fixtures in its repository
(`tests/fixtures/materials/`), not as a runtime package destruction must install. Trade-off accepted: about 80 lines
of mirrored types against a dependency-free core.

This is also why three-avbd's own `three-avbd/materials` entry (§8, M1) must have no runtime import of `three` or of
the GPU solver: it is the resolver `/avbd` calls, and Node tooling (cook scripts) calls it too.

### 5.3 How destruction's presets map

Source: `packages/destruction/src/materials/presets.ts` at their `origin/main` `aaf77bb`; their adapter options in
`packages/destruction/src/avbd/index.ts`.

| Destruction preset | Its density (t/m³) | Physical block (proposed) | Stays in the extension |
|---|---:|---|---|
| `concrete` | 2.4 | `base: 'concrete'` | strength 6000, breakSpeed 5, toughness 1.5, maxDepth 3, minVolume, contact, jointStrength 1.4, looks |
| `brick` | 1.8 | `base: 'brick'` | brick pattern, contact, jointStrength 0.55, looks |
| `stone` | 2.4 | `base: 'stone'` (2,600 kg/m³ here; theirs is concrete's 2.4) | as concrete |
| `oak` | 0.6 | `base: 'wood'`, density 600 | grain pattern, contact, jointStrength 0.8 |
| `glass` | 2.5 | `base: 'glass'` | shatter pattern, strength 60, breakSpeed 3 |
| `ceramic` | 2.3 | `base: 'ceramic'` | shatter pattern, breakSpeed 4 |
| `steel-sheet`, `steel` | 7.8 | `base: 'steel'` | maxDepth 0, jointStrength 0.5 / 6 |
| `plastic` | 1.0 | `base: 'plastic'`, density 1,000 | |
| `drywall` | 0.5 | `base: 'wood'`-like, density 500 (no physical preset proposed) | jointStrength 0.15, looks |
| `rubber` | 1.1 | `base: 'rubber'` | maxDepth 0 |

Friction is a per-object option in destruction (`friction?: number`, default 0.5, `index.ts:75`, `:707`), not a
preset field; the physical block gives each preset one. Their `jointStrength` multiplies a link capacity computed as
`strength · area · density · g` (`index.ts:1198`), which is a fracture model and stays theirs.

**Units: a conversion, not a mismatch** (corrected 2026-12-08 at the three-destruction lead's request; the first
draft said destruction's densities were "t/m³ in name but kg/m³ at the solver"). Destruction uses one consistent
system: tonnes, metres and seconds, so `mass = density · volume` is in tonnes, forces are in kN and torques in kN·m.
Since its #194 its joint thresholds (`yieldTorque`, `breakTorque`, `breakPull`) are calibrated in real kN and kN·m,
and its `strength` thresholds at that scale. That system is deliberate and stays destruction's. Resolving a
three-avbd preset (SI, kg/m³) for a tonne-system host is a unit conversion: a `densityScale` of 0.001 (kg → t),
applied when destruction resolves, keeps its tonne system unchanged. three-avbd's presets stay SI.

### 5.4 What destruction must change to move to three-avbd 0.5

Correction to the brief: destruction's `origin/main` already targets 0.4 (`"three-avbd": ">=0.4.0-rc.1 <0.5.0"`,
dev `0.4.0-rc.1`, `packages/destruction/package.json:69`, `:88`). Its local `main` checkout on this machine is 39
commits behind and still shows 0.3.0; that checkout was not touched.

1. **Widen the peer range** to admit 0.5 when Steven approves the move.
2. **It drives the solver through `three-avbd/advanced`**: `GpuSolver3D`, `Rigid`, `Solver`, `hull`, `sphere` and
   raw record layouts (`engine.ts:3-5`), z-up. That entry is the "unstable 0.x integration contract"
   ([RELEASE_0.4](RELEASE_0.4.md) §Package). Materials add nothing it must change: the World-level `material` option
   never reaches `GpuSolver3D`. Any record or layout change in 0.5, for any reason, is what would break it, and that
   is checked separately at release.
3. **To adopt materials** (optional, after the move): mirror the schema types in core (§5.2 A), call
   `three-avbd/materials`' resolver in `/avbd`, and feed the resolved friction and density into `BodyDesc`
   (`engine.ts` `BodyBase`, which takes `mass` and `friction` today) with the `densityScale` of §5.3.
4. **Names:** its `MaterialPreset`, `MaterialName` and `materialPreset` do not clash with `PhysicsMaterial`; keep its
   names. Its `strength` and `toughness` must not appear in three-avbd's common block (they would mean different
   things), which §3.1 already avoids.

5. **Mass-independent defaults at tonne scale (three-avbd's side).** Several solver defaults are absolute numbers
   tuned on kilogram-scale scenes: the penalty floor `PENALTY_MIN` = 1 that new joint and contact rows start from,
   and the ramps above it. A host whose masses are in tonnes therefore sees different behaviour from the same scene in
   kilograms. A fixed joint made under load starts slack and drops before it catches: 0.007 rad in tonnes against
   0.29 rad in kilograms for a beam held at 1.25× its weight torque. This is STE-3755, which is **open and not fixed
   in 0.5**; its measured candidate starts were tuned, not predicted, and it is parked. Until it is fixed:
   - `joints.initialPenalty` (World; N/m, STE-3664) starts fixed and ball joints' **pull** rows at a chosen penalty
     instead of 1. It does not cover angle rows, and break forces tuned for the default start may need re-scaling.
     Destruction drives `GpuSolver3D` through `three-avbd/advanced`, not World, so whether the same start is reachable
     there must be checked at the move, not assumed.
   - The material contract (§3) does not change these defaults. A preset's density is resolved and scaled by the host
     (§5.3); the solver's stiffness defaults do not read the material, so no preset assumes kilogram masses beyond its
     density.
   A tonne-scale host should therefore expect STE-3755's slack start at 0.5 as at 0.4. The fix belongs in three-avbd,
   with matching behaviour in kilograms and tonnes as one of its acceptance bounds.

## 6. Cost and risk

| Risk | Where | Handling |
|---|---|---|
| SI presets beside default-density bodies make 1,000:1 mass ratios | §1.2 | Calibration "mass scale" test; docs say mix scales knowingly; `default` preset is exactly today's |
| Authors expect `'rubber'` to bounce | §1.3 | Restitution carried and reported inert; `world.capabilities` stays without restitution; the bounce test is visible as pending |
| Cloth stretch presets look stiffer or softer at other resolutions | §3.6 | The conversion is exact only on a uniform triangulation; the hang test runs at two resolutions |
| A preset table change silently changes saved scenes | §3.7 | Specs store resolved values; the material is provenance |
| Mirrored types in destruction drift | §5.2 | Fixtures plus the version field |
| Voxel tets give staircase boundaries | §4.1 | Reported surface error; optional boundary snap; `.node/.ele` reader for better meshes |

## 7. Alternatives not proposed

- **A material table bound in the solver** (an index per body into a GPU array of materials). It would allow live
  changes and per-pair rules, but spends a storage binding that the `solve` layout does not have
  (RESTITUTION_DESIGN §4, DEFORMABLES_DESIGN §3.3).
- **Classes (`new PhysicsMaterial(...)`)** with methods. Fails the plain-data requirement of §5.2 and JSON round trips.
- **Inferring the kind from the mesh.** Guesses wrong (§4.1).
- **Adopting KHR_physics_rigid_bodies as the contract.** It covers rigid friction and restitution only, and is a draft.

## 8. Phased plan

| Slice | What | Tests | Version |
|---|---|---|---|
| **M1** | `three-avbd/materials`: `PhysicsMaterial` types, `validateMaterial`, `resolveMaterial(material, overrides)` with the merge order of §3.4, the rigid presets of §3.2 and `default`, pure mappers `bodyOptionsFrom`, `particleOptionsFrom`, `compoundPartsFrom`. No runtime import of `three` or the solver. Conformance fixtures in `tests/fixtures/materials/` | CPU: validation (every field's range, reserved-field notes, unknown fields refused except under `extensions`), merge order, mapper outputs exact. GPU: sugar identity (bit-identical 600 steps for 3 presets); rigid calibration (mass, stick angle, slide distance, mass scale) | **v0.5: cheap, no World, shader or spec change** |
| M2 | `material` option on `addBox`, `addSphere`, `addCapsule`, `addHull`, `addCompound`, `addStaticMesh`, `addHeightfield`, `addParticles`, `addCloth`, `addTets` (sugar over M1); `Body.material` read-only | Bit-identity per call; explicit option wins | v0.5 if M1 lands early, else v0.6 |
| M3 | Solid, cloth and rod presets with their calibration tests; tet mass helper (`tetMasses(positions, tets, density)`); `cloth.stretch` sheet-to-edge conversion | §3.3 rows for solid, cloth, rod | v0.6 |
| M4 | Spec provenance (`materials[].material`, `material` indices; `World.load` accepts them); `physicsFromUserData` | Spec round trip; specs without materials keep their bytes and hash | v0.6 |
| M5 | `cookBody`: rigid via `cookCollider` (and `'auto'` once MI-2 lands), solid via the voxel path with embedding, cloth as is or UV grid, rod resampling; report blocks; sidecar version 2 | Determinism (same bytes twice); voxel volume within the reported error; a cooked bunny jelly settles; colliders-only sidecars unchanged | v0.6 |
| M6 | Painted overrides beyond cloth (tets per SOFT_BODY_DESIGN §8 item 4; per-particle friction) | Repaint parity with a fresh build | v0.6 |
| M7 | World-level friction combine rule; static/dynamic friction | Default byte-identical; per-rule slide tests | v0.6 or later |
| — | Restitution | G2's own gates (RESTITUTION_DESIGN §7), with the velocity-pass method of §1.3 as the next CPU experiment | after G2 |

**Cheap enough for v0.5 this week:** M1 only, and M2 if M1 merges early. Restitution is not (§1.3).

## 9. Decisions for the owner

| # | Decision | Recommendation |
|---|---|---|
| 1 | Units | **Presets in SI** (kg/m³, Pa, N/m, N·m); library defaults unchanged (density 1); a `default` preset equal to today's |
| 2 | Restitution in the contract before G2 | **Carry it** (typed, validated, round-tripped, reported inert); the World does not act on it; rebound tests registered as pending |
| 3 | Combine rules | **Geometric mean only in v0.5**, named; a World-level rule as a shader variant later; per-material precedence deferred |
| 4 | Scene spec | **Resolved values stay authoritative; material is provenance** under a version that only specs using it take |
| 5 | three-destruction | **(A) mirrored versioned schema in their core plus (B) resolution in their `/avbd`**; three-avbd publishes fixtures; destruction keeps its own density scale when moving (`densityScale` 0.001) |
| 6 | Entry | **A new `three-avbd/materials` entry** with no runtime import of `three` or the solver |
| 7 | Soft-body meshing | **Voxel path first**, `.node/.ele` reader second; no Delaunay or tetrahedraliser dependency |
| 8 | Cloth remeshing | **As is plus UV-space grid**; no isotropic remesher yet |
| 9 | First slice | **M1** as specified in §8 |

## 10. What I did not verify

- **Nothing was run.** Every preset value is unmeasured in this solver; every tolerance in §3.3 is a proposal to be
  fixed before the first run.
- The behaviour of the World at SI densities (masses 1,000 times today's defaults) is unmeasured; the mass-scale test
  exists to find out.
- The 2D-modulus conversion for cloth stretch is the textbook result for a uniform triangular spring lattice; this
  solver's ramped, strain-limited edges were not checked against it.
- Engine facts in §2 come from public documentation and source pages read on 2026-12-08 (Sources); Epic's pages were
  read through its documentation feed for UE 5.7. The unverified cells are listed under the table. Engine internals
  beyond their documentation and the cited source files were not read.
- The Peirce relation is from a patent that cites ASTM D1388 (the standard's text is paywalled); the 41.5° angle is
  from another patent describing the standard tester. The lattice modulus is quoted from Alben et al., who cite Seung
  and Nelson (1988); the original was not read.
- three-destruction's demos were not run; the unit analysis in §5.3 is from reading `index.ts`.
- Whether `GLTFLoader` in the pinned three.js copies `extras` to `userData` on every object type was not re-checked
  in source for this note.

## Sources

Repository (at `ed3fa12`): `src/lib/world.ts`, `src/lib/particles.ts`, `src/lib/cloth.ts`, `src/lib/compound.ts`,
`src/lib/static-mesh.ts`, `src/lib/heightfield.ts`, `src/lib/world-validation.ts`, `src/cook/collider.ts`,
`src/cook/sidecar.ts`, `src/scene/spec.ts`, `src/scene/world3d.ts`, `src/avbd3d/gpu/wgsl-*.ts` (friction sites),
`src/avbd3d/ref/manifold.ts`, `examples/jelly-pour-scene.ts`; docs RESTITUTION_DESIGN, MESH_INGEST_DESIGN,
DEFORMABLES_DESIGN, SOFT_BODY_DESIGN, RODS_DESIGN, CLOTH_DESIGN, SCENE_SPEC, RELEASE_0.4.

three-destruction (read only, `origin/main` `aaf77bb`): `packages/destruction/src/materials/presets.ts`,
`packages/destruction/src/avbd/index.ts`, `packages/destruction/src/avbd/engine.ts`, `packages/destruction/package.json`.

External (public documentation, read 2026-12-08):

- Unreal Engine (UE 5.7 documentation):
  [UPhysicalMaterial](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Runtime/PhysicsCore/UPhysicalMaterial),
  [FPhysicalMaterialStrength](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Runtime/PhysicsCore/FPhysicalMaterialStrength),
  [physical materials reference](https://dev.epicgames.com/documentation/en-us/unreal-engine/physical-materials-reference-for-unreal-engine),
  [UPhysicsSettingsCore](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Runtime/PhysicsCore/UPhysicsSettingsCore),
  [Chaos Cloth Dataflow nodes](https://dev.epicgames.com/documentation/en-us/unreal-engine/node-reference/Dataflow/)
  (`SimulationMaxDistanceConfig`, `SimulationBackstopConfig`, `SimulationStretchConfig`, `SimulationBendingConfig`,
  `SimulationAnimDriveConfig`, `SimulationAerodynamicsConfig`),
  [Chaos Flesh overview](https://dev.epicgames.com/documentation/en-us/unreal-engine/chaos-flesh-overview),
  [SetFleshDefaultProperties](https://dev.epicgames.com/documentation/en-us/unreal-engine/node-reference/Dataflow/SetFleshDefaultProperties),
  [Chaos Destruction overview](https://dev.epicgames.com/documentation/en-us/unreal-engine/destruction-overview),
  [EDamageModelTypeEnum](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Runtime/Chaos/EDamageModelTypeEnum).
- Houdini: [Vellum Constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html),
  [Vellum attributes](https://www.sidefx.com/docs/houdini/vellum/vellumattributes.html),
  [Vellum soft bodies](https://www.sidefx.com/docs/houdini/vellum/softbody.html),
  [ARAP constraints](https://www.sidefx.com/docs/houdini/vellum/arap.html),
  [TetConform](https://www.sidefx.com/docs/houdini/nodes/sop/tetconform.html),
  [TetEmbed](https://www.sidefx.com/docs/houdini/nodes/sop/tetembed.html),
  [RBD Material Fracture](https://www.sidefx.com/docs/houdini/nodes/sop/rbdmaterialfracture.html),
  [RBD Configure](https://www.sidefx.com/docs/houdini/nodes/sop/rbdconfigure.html),
  [RBD Constraint Properties](https://www.sidefx.com/docs/houdini/nodes/sop/rbdconstraintproperties.html),
  [RBD Packed Object](https://www.sidefx.com/docs/houdini/nodes/dop/rbdpackedobject.html).
- PhysX 5: [PxCombineMode](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/_api_build/structPxCombineMode.html),
  [PxMaterial](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/_api_build/classPxMaterial.html),
  [rigid body dynamics (compliant contact)](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html),
  [PxSceneDesc](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxSceneDesc.html),
  [PxRigidDynamic](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxRigidDynamic.html),
  [PxDeformableVolumeMaterial](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxDeformableVolumeMaterial.html),
  [PxDeformableSurfaceMaterial](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxDeformableSurfaceMaterial.html),
  [deformable volumes](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/docs/DeformableVolume.html),
  [PxTetMaker](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxTetMaker.html).
- Jolt: [PhysicsMaterial.h](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/Collision/PhysicsMaterial.h),
  [PhysicsSystem.h](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/PhysicsSystem.h),
  [PhysicsSettings.h](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/PhysicsSettings.h),
  [SoftBodySharedSettings.h](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/SoftBody/SoftBodySharedSettings.h).
- Rapier: [CoefficientCombineRule](https://docs.rs/rapier3d/latest/rapier3d/dynamics/enum.CoefficientCombineRule.html),
  [colliders (JavaScript guide)](https://rapier.rs/docs/user_guides/javascript/colliders),
  [RigidBodyActivation](https://docs.rs/rapier3d/latest/rapier3d/dynamics/struct.RigidBodyActivation.html).
- Bullet: [btManifoldResult.cpp](https://github.com/bulletphysics/bullet3/blob/master/src/BulletCollision/CollisionDispatch/btManifoldResult.cpp)
  and `btCollisionObject.h` beside it.
- Box2D: [simulation documentation](https://box2d.org/documentation/md_simulation.html); `src/solver.c` and
  `src/contact_solver.c` in [erincatto/box2d](https://github.com/erincatto/box2d).
- glTF: [Khronos extension registry](https://github.com/KhronosGroup/glTF/blob/main/extensions/README.md),
  [KHR_physics_rigid_bodies draft](https://github.com/eoineoineoin/glTF_Physics/blob/master/extensions/2.0/Khronos/KHR_physics_rigid_bodies/README.md),
  [OMI_physics_body collider](https://github.com/omigroup/gltf-extensions/blob/main/extensions/2.0/OMI_physics_body/README.collider.md).
- Papers: Müller, Macklin, Chentanez, Jeschke, Kim, [Detailed Rigid Body Simulation with Extended Position Based
  Dynamics](https://matthias-research.github.io/pages/publications/PBDBodies.pdf) (SCA 2020); Giles, Diaz, Yuksel,
  [Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd/Augmented_VBD-SIGGRAPH25.pdf)
  (SIGGRAPH 2025) and its demo [savant117/avbd-demo2d](https://github.com/savant117/avbd-demo2d); Alben et al.,
  [arXiv:1904.09198](https://arxiv.org/abs/1904.09198) (triangular lattice: stretching rigidity 2k/√3, ν = 1/3).
- Meshing and licences: [TetGen](https://www.wias-berlin.de/software/index.jsp?id=TetGen&lang=1),
  [fTetWild](https://github.com/wildmeshing/fTetWild), [TetWild](https://github.com/Yixin-Hu/TetWild),
  [Ten Minute Physics tet plugin](https://github.com/matthias-research/pages/blob/master/tenMinutePhysics/BlenderTetPlugin.py),
  [pmp-library](https://github.com/pmp-library/pmp-library), [meshoptimizer](https://github.com/zeux/meshoptimizer).
- Values: Engineering ToolBox [friction coefficients](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html),
  [densities of solids](https://www.engineeringtoolbox.com/density-solids-d_1265.html),
  [wood densities](https://www.engineeringtoolbox.com/wood-density-d_40.html); gelatin phantom moduli
  [arXiv:2406.09947](https://arxiv.org/abs/2406.09947); silicone moduli
  [PMC10725245](https://pmc.ncbi.nlm.nih.gov/articles/PMC10725245/); Peirce cantilever
  [ASTM D1388 scope](https://store.astm.org/d1388-18.html), [US7854017B2](https://patents.google.com/patent/US7854017B2/en)
  (c = o/2, G = W·c³), [US3994771A](https://patents.google.com/patent/US3994771A/en) (41.5° deflection).
