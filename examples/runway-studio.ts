// Lighting and fabrics for the runway. The page owns the renderer, camera and animation loop.
import * as THREE from 'three/webgpu';
import { color, cos, float, fwidth, mix, positionGeometry, sin, smoothstep, uv } from 'three/tsl';
import { RUNWAY } from './fashion-runway-scene.ts';

// Reflect a broad warm key, cool strip and overhead softbox without drawing them in the camera.
function softboxes(renderer: THREE.WebGPURenderer) {
  const capture = new THREE.Scene();
  capture.background = new THREE.Color(0x424455);
  const generator = new THREE.PMREMGenerator(renderer);
  const plane = new THREE.PlaneGeometry();
  const panels: THREE.MeshBasicNodeMaterial[] = [];
  try {
    for (const [x, y, z, w, h, tint, power] of [
      [-4, 3, 4, 5, 5, 0xffeedb, 3.5],
      [4, 1, -4, 1.4, 7, 0xd4e1ff, 5],
      [0, 6, 0.1, 3, 8, 0xfff7ed, 2.5],
    ]) {
      const mat = new THREE.MeshBasicNodeMaterial({ color: new THREE.Color(tint).multiplyScalar(power) });
      panels.push(mat);
      const panel = new THREE.Mesh(plane, mat);
      panel.position.set(x, y, z);
      panel.scale.set(w, h, 1);
      panel.lookAt(0, 0, 0);
      capture.add(panel);
    }
    return generator.fromScene(capture, 0, 0.1, 16, { size: 128 });
  } finally {
    generator.dispose();
    plane.dispose();
    for (const panel of panels) panel.dispose();
  }
}

/** Install once after renderer.init(). Release before disposing the renderer. */
export function createRunwayStudio(renderer: THREE.WebGPURenderer, scene: THREE.Scene): () => void {
  const previous = { background: scene.background, environment: scene.environment, environmentIntensity: scene.environmentIntensity };
  const reflection = softboxes(renderer);
  const studio = new THREE.Group();
  const key = new THREE.DirectionalLight(0xffeee0, 2.05);
  key.position.set(-4, 7, 5);
  key.target.position.y = 1;
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  // Cover the full 9 m runway, including both turns. ClothMesh computes normals in its
  // material, so a normal bias based on the undeformed vertex attribute would be wrong.
  Object.assign(key.shadow.camera, { left: -5, right: 5, bottom: -5, top: 5, near: 0.5, far: 18 });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.bias = -0.00024;
  const rim = new THREE.DirectionalLight(0xd8e6ff, 1.55);
  rim.position.set(4, 3, -5);
  const fill = new THREE.HemisphereLight(0xfff7ec, 0x97848a, 0.42);
  studio.add(key, key.target, rim, fill);

  // A continuous, softly uplighted backdrop around the circuit. The folds repeat
  // an integer number of times around the open cylinder, including the seam.
  const wall = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide });
  const height = uv().y;
  const fold = cos(uv().x.mul(Math.PI * 2 * 96)).mul(0.055).add(0.945);
  const glow = smoothstep(0, 0.17, height).mul(smoothstep(0.18, 0.78, height).oneMinus());
  wall.colorNode = mix(color(0x161723), color(0x58525b), glow).mul(fold) as unknown as THREE.Node<'color'>;
  const backdrop = new THREE.Mesh(new THREE.CylinderGeometry(11, 11, 10, 128, 1, true), wall);
  backdrop.position.y = 5;
  studio.add(backdrop);

  // Inlaid brass guides visually separate the actual platform from the floor beneath it.
  const trim = new THREE.MeshStandardNodeMaterial({ color: 0xc79f72, roughness: 0.32, metalness: 0.65 });
  const rail = new THREE.BoxGeometry(0.012, 0.003, RUNWAY.length - 0.08);
  for (const side of [-1, 1]) {
    const inlay = new THREE.Mesh(rail, trim);
    inlay.position.set(side * (RUNWAY.width / 2 - 0.045), RUNWAY.height, 0);
    studio.add(inlay);
  }

  scene.background = new THREE.Color(0x161723);
  scene.environment = reflection.texture;
  scene.environmentIntensity = 0.75;
  scene.add(studio);
  let disposed = false;
  return () => {
    if (disposed) return;
    disposed = true;
    scene.remove(studio);
    Object.assign(scene, previous);
    key.dispose();
    rim.dispose();
    fill.dispose();
    rail.dispose();
    trim.dispose();
    backdrop.geometry.dispose();
    wall.dispose();
    reflection.dispose();
  };
}

/** ClothMesh supplies the deformed position and two-sided normal. The source position
 * attribute stays in metres in the rest pose, so fine threads move with the fabric. */
export function runwayFabric(tint: number, silk: boolean): THREE.MeshPhysicalNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial({
    color: tint,
    sheen: silk ? 0.72 : 0.19,
    sheenColor: new THREE.Color(tint).lerp(new THREE.Color(0xfff2e1), silk ? 0.64 : 0.42),
    sheenRoughness: silk ? 0.28 : 0.72,
  });
  // Two crossed thread directions on the garment. Fade before a thread is subpixel
  // to avoid moiré and glitter when the skirt ripples or the camera pulls away.
  const { x, y, z } = positionGeometry;
  const across = x.add(z.mul(0.71));
  const frequency = silk ? 380 : 255;
  const thread = (p: THREE.Node<'float'>) => sin(p.mul(2 * Math.PI)).mul(smoothstep(0.2, 0.48, fwidth(p)).oneMinus());
  const warp = thread(across.add(y.mul(0.24)).mul(frequency));
  const weft = thread(y.sub(across.mul(0.24)).mul(frequency));
  mat.roughnessNode = float(silk ? 0.355 : 0.82).add(warp.add(weft).mul(silk ? 0.032 : 0.047));
  return mat;
}
