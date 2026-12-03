// Particles on the public World API: a sheet of particles held by distance constraints, one corner
// pinned and another attached to a kinematic target that circles, falling onto a sphere and a
// block. The scene is particle-sheet-scene.ts; this file draws it. Particles are drawn straight
// from the GPU by ParticleMesh, as BodyMesh draws bodies: nothing is read back to draw.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ParticleMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildParticleSheet, SHEET, WORLD } from './particle-sheet-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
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
  camera.position.set(2.6, 2.6, 3.4);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, 1.2, 0);
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.5);
  sun.position.set(3, 6, 2);
  sun.castShadow = true;
  sun.shadow.camera.left = sun.shadow.camera.bottom = -3;
  sun.shadow.camera.right = sun.shadow.camera.top = 3;
  scene.add(sun);

  // A particle region (maxParticles) and a target record (maxTargets); two steps per 60 Hz frame
  const world = startup.own(await World.create({ renderer, ...WORLD }), w => w.destroy());
  const sheet = buildParticleSheet(world);
  status.textContent = 'Running. Drag to orbit, scroll to zoom. The yellow marker is the target.';

  const boxes = new BodyMesh(world, { bodies: 'box', material: new THREE.MeshStandardNodeMaterial({ color: 0xd9c9a8, roughness: 0.7 }) });
  const spheres = new BodyMesh(world, { bodies: 'sphere', material: new THREE.MeshStandardNodeMaterial({ color: 0x8a96a3, roughness: 0.5 }) });
  const particles = new ParticleMesh(world, { set: sheet.sheet, material: new THREE.MeshStandardNodeMaterial({ color: 0xc8553d, roughness: 0.4 }) });
  boxes.castShadow = boxes.receiveShadow = spheres.castShadow = spheres.receiveShadow = particles.castShadow = true;
  // The target, drawn where it is set (it lives on the host; nothing is read back)
  const marker = new THREE.Mesh(new THREE.SphereGeometry(2 * SHEET.radius, 16, 8), new THREE.MeshBasicNodeMaterial({ color: 0xffd24a }));
  scene.add(boxes, spheres, particles, marker);

  let time = 0;
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    time += dt;
    // Once per frame: the steps of this update carry the attached corner along the way there
    sheet.frame(time);
    marker.position.set(...sheet.targetAt(time));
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
  Object.assign(window, { world, sheet });
} catch (error) {
  await startup.fail(error);
}
