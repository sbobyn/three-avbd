// A particle flag on a jointed pole, on the public World API (after the AVBD paper's Fig. 5, with
// no wind): throw balls at it, or sway the pole's base on its kinematic target. The scene is
// flag-pole-scene.ts; this file draws it and handles the controls. Particles are drawn straight
// from the GPU by ParticleMesh and bodies by BodyMesh: nothing is read back to draw.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ParticleMesh, recommendedLimits, type Vec3, World } from '../src/lib/index.ts';
import { buildFlagPole, WORLD } from './flag-pole-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const throwButton = document.getElementById('throw') as HTMLButtonElement;
const swayButton = document.getElementById('sway') as HTMLButtonElement;
const startup = startExample(status);
try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  renderer.setPixelRatio(devicePixelRatio);
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = true;
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101216);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 100);
  camera.position.set(2.8, 2.8, 5.6);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0.6, 2.2, 0);
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.5);
  sun.position.set(3, 7, 4);
  sun.castShadow = true;
  sun.shadow.camera.left = sun.shadow.camera.bottom = -4;
  sun.shadow.camera.right = sun.shadow.camera.top = 4;
  scene.add(sun);

  // A particle region (maxParticles) and a target record for the base; four steps per 60 Hz frame (dt 1/240)
  const world = startup.own(await World.create({ renderer, ...WORLD }), w => w.destroy());
  const flagPole = buildFlagPole(world);

  const boxes = new BodyMesh(world, { bodies: 'box', material: new THREE.MeshStandardNodeMaterial({ color: 0xd9c9a8, roughness: 0.7 }) });
  flagPole.pole.forEach((segment, k) => boxes.setColor(segment, k % 2 ? 0xb8bec6 : 0x8a96a3));
  const balls = new BodyMesh(world, { bodies: 'sphere', material: new THREE.MeshStandardNodeMaterial({ color: 0xe0b44a, roughness: 0.5 }) });
  const flag = new ParticleMesh(world, { set: flagPole.flag, material: new THREE.MeshStandardNodeMaterial({ color: 0xc8553d, roughness: 0.4 }) });
  boxes.castShadow = boxes.receiveShadow = balls.castShadow = flag.castShadow = true;
  scene.add(boxes, balls, flag);

  // Aim: where the pointer's ray meets the plane of the pole and the flag (z = 0), else the flag:
  // with no wind it hangs beside the pole from its two points (its particles' mean is near
  // (0.1, 2.5, 0.1) m after 2 s, measured headless), so a little out from the pole there
  const pointer = new THREE.Vector2();
  let pointed = false;
  const onPointer = (event: PointerEvent) => {
    pointer.set((event.clientX / innerWidth) * 2 - 1, -(event.clientY / innerHeight) * 2 + 1);
    pointed = true;
  };
  renderer.domElement.addEventListener('pointermove', onPointer);
  startup.own(onPointer, callback => renderer.domElement.removeEventListener('pointermove', callback));
  const middle: Vec3 = [0.25, 2.6, 0];
  const raycaster = new THREE.Raycaster();
  const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
  const throwBall = (atPointer: boolean) => {
    let to: Vec3 = middle;
    const hit = new THREE.Vector3();
    if (atPointer && pointed) {
      raycaster.setFromCamera(pointer, camera);
      if (raycaster.ray.intersectPlane(plane, hit) && hit.distanceTo(camera.position) < 30) to = [hit.x, hit.y, hit.z];
    }
    // From just in front of the camera, towards the aim
    const from = camera.position.clone().addScaledVector(new THREE.Vector3(...to).sub(camera.position).normalize(), 0.6);
    flagPole.throwBall([from.x, from.y, from.z], to);
  };

  let time = 0;
  const setSway = (on: boolean) => {
    flagPole.setSway(on, time);
    swayButton.textContent = on ? 'Stop the sway (S)' : 'Sway the base (S)';
    swayButton.setAttribute('aria-pressed', String(on));
  };
  throwButton.addEventListener('click', () => throwBall(false));
  swayButton.addEventListener('click', () => setSway(!flagPole.swaying));
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.repeat) return;
    // Space on a focused button presses that button instead
    if (event.code === 'Space' && !(event.target instanceof HTMLButtonElement)) { event.preventDefault(); throwBall(true); }
    if (event.code === 'KeyS') setSway(!flagPole.swaying);
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));
  throwButton.disabled = swayButton.disabled = false;
  status.textContent = 'Running. Space throws a ball where you point; drag to orbit, scroll to zoom.';

  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    time += dt;
    // Once per frame: the steps of this update carry the base along the way there
    flagPole.frame(time);
    world.update(dt);
    controls.update();
    renderer.render(scene, camera);
  });

  const resize = () => {
    if (startup.stopped) return;
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, callback => removeEventListener('resize', callback));
  Object.assign(window, { world, flagPole });
} catch (error) {
  await startup.fail(error);
}
