// Load a scene file (a scene spec as JSON) with World.load, run it, and save the running World back out with
// world.describe(). The samples are examples/scenes/*.scene.json; docs/USER_GUIDE.md "Make your own scene file"
// says how to write one. Everything comes from the public package, so this file can be copied as it is.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, type HullShape, ParticleMesh, recommendedLimits, sceneSpecToJSON, type SceneWorld, World } from 'three-avbd';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const SAMPLES: Record<string, URL> = {
  pyramid: new URL('./scenes/pyramid.scene.json', import.meta.url),
  joints: new URL('./scenes/joints.scene.json', import.meta.url),
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $<HTMLDivElement>('status');
const sample = $<HTMLSelectElement>('sample');
const file = $<HTMLInputElement>('file');
const text = $<HTMLTextAreaElement>('json');
const loadButton = $<HTMLButtonElement>('load');
const pauseButton = $<HTMLButtonElement>('pause');
const saveButton = $<HTMLButtonElement>('save');
const message = (error: unknown) => error instanceof Error ? error.message : String(error);

const startup = startExample(status);
try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  renderer.setPixelRatio(devicePixelRatio);
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101216);
  const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 1000);
  const sky = new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.5);
  const sun = new THREE.DirectionalLight(0xffffff, 2.5);
  scene.add(sky, sun);
  const materials = {
    box: new THREE.MeshStandardNodeMaterial({ color: 0xd9c9a8, roughness: 0.7 }),
    sphere: new THREE.MeshStandardNodeMaterial({ color: 0xc8553d, roughness: 0.4 }),
    capsule: new THREE.MeshStandardNodeMaterial({ color: 0x6f9fd8, roughness: 0.5 }),
    hull: new THREE.MeshStandardNodeMaterial({ color: 0x8a8f96, roughness: 0.9 }),
    particle: new THREE.MeshStandardNodeMaterial({ color: 0x9ccf7a, roughness: 0.6 }),
  };
  startup.own(materials, m => Object.values(m).forEach(x => x.dispose()));

  /** The scene running now: its World, what draws it, and the camera controls made for its up axis. */
  let current: { loaded: SceneWorld; json: string; meshes: THREE.Mesh[]; controls: OrbitControls } | null = null;
  let paused = false;
  const release = (run: NonNullable<typeof current>) => {
    for (const mesh of run.meshes) { scene.remove(mesh); mesh.geometry.dispose(); }
    run.controls.dispose();
    run.loaded.world.destroy();
  };
  startup.own(() => current, get => { const run = get(); if (run) release(run); });

  /** Build a World from `json`, draw it and aim the camera; the previous scene is kept if this one fails. */
  async function load(json: string, label: string) {
    status.textContent = `Loading ${label}…`;
    let loaded: SceneWorld;
    try {
      loaded = await World.load(json, { renderer });
    } catch (error) {
      status.textContent = `Could not load ${label}: ${message(error)}${current ? ' The previous scene is still running.' : ''}`;
      return;
    }
    if (startup.stopped) { loaded.world.destroy(); return; }
    const { world, spec, bodies } = loaded;
    const meshes: THREE.Mesh[] = [];
    // One mesh a shape draws every body of it, and every compound's parts of it
    for (const shape of ['box', 'sphere', 'capsule'] as const) meshes.push(new BodyMesh(world, { bodies: shape, material: materials[shape] }));
    for (const hull of new Set(bodies.map(b => b.hull).filter((h): h is HullShape => !!h))) meshes.push(new BodyMesh(world, { bodies: hull, material: materials.hull }));
    if (loaded.particleSets.length > 0) meshes.push(new ParticleMesh(world, { material: materials.particle }));
    scene.add(...meshes);

    // Up is against gravity: a number is along z (the spec's `up`), a vector is in world axes
    const g = spec.gravity;
    const up = typeof g === 'number' ? new THREE.Vector3(0, 0, g <= 0 ? 1 : -1) : new THREE.Vector3(...g).negate().normalize();
    if (up.lengthSq() === 0) up.set(0, 0, 1);
    camera.up.copy(up);
    // Frame the bodies that move (the ground is often far larger than the scene)
    const box = new THREE.Box3();
    for (const b of spec.bodies) if (b.mass > 0) box.expandByPoint(new THREE.Vector3(...b.position));
    if (box.isEmpty()) for (const b of spec.bodies) box.expandByPoint(new THREE.Vector3(...b.position));
    if (box.isEmpty()) box.set(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));
    const centre = box.getCenter(new THREE.Vector3());
    const radius = Math.max(2, box.getSize(new THREE.Vector3()).length() / 2);
    const side = Math.abs(up.y) > 0.9 ? new THREE.Vector3(1, 0, 0.6) : new THREE.Vector3(0.8, -1, 0);
    camera.position.copy(centre).addScaledVector(side.normalize(), radius * 2.6).addScaledVector(up, radius * 0.9);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(centre);
    sun.position.copy(centre).addScaledVector(up, 30).add(new THREE.Vector3(8, 6, 4));

    if (current) release(current);
    current = { loaded, json, meshes, controls };
    paused = false;
    pauseButton.textContent = 'Pause';
    text.value = json;
    const joints = spec.constraints.length, particles = spec.particles?.length ?? 0;
    status.textContent = `${spec.name || label}: ${bodies.length} bodies, ${joints} constraints${particles ? `, ${particles} particles` : ''} (spec version ${spec.version}). Drag to orbit, scroll to zoom.`;
  }

  async function loadSample(name: string) {
    let json: string;
    try {
      const response = await fetch(SAMPLES[name]);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      json = await response.text();
    } catch (error) {
      status.textContent = `Could not fetch the ${name} sample: ${message(error)}`;
      return;
    }
    await load(json, `the ${name} sample`);
  }

  // Save: poses come back from the GPU first, then describe writes the World as a spec (or lists what it cannot hold)
  async function save() {
    if (!current) return;
    const { world, spec } = current.loaded;
    try {
      await world.read();
      const json = sceneSpecToJSON(world.describe());
      text.value = json;
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob([json], { type: 'application/json' }));
      link.download = `${(spec.name || 'scene').replace(/[^\w-]+/g, '-')}.scene.json`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 0);
      status.textContent = `Saved ${link.download}: the World as it is now. Load it to start again from here.`;
    } catch (error) {
      status.textContent = `Could not save: ${message(error)}`;
    }
  }

  sample.addEventListener('change', () => startup.guard(loadSample(sample.value)));
  file.addEventListener('change', () => {
    const chosen = file.files?.[0];
    if (chosen) startup.guard(chosen.text().then(json => load(json, chosen.name)));
  });
  loadButton.addEventListener('click', () => startup.guard(load(text.value, 'the pasted JSON')));
  pauseButton.addEventListener('click', () => { paused = !paused; pauseButton.textContent = paused ? 'Play' : 'Pause'; });
  saveButton.addEventListener('click', () => startup.guard(save()));

  await loadSample(sample.value);
  for (const control of [sample, file, loadButton, pauseButton, saveButton]) control.disabled = false;

  let previous: number | null = null;
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    if (!current) return;
    if (!paused) current.loaded.world.update(dt);
    current.controls.update();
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
  Object.assign(window, { scene: () => current?.loaded });
} catch (error) {
  await startup.fail(error);
}
