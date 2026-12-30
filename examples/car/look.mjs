// Copied from Steven Bobyn's agent-config, skills/shared-tech/look/look.mjs, 2026-12-29. Changed here: `userData.overlay`.
// One lighting and finish setup for Three.js WebGPU scenes: sun, sky, reflections, haze, shadows,
// contact shadow, anti-aliasing, bloom, film curve and grade. Three 0.185 to 0.188.
// Sky from three-city `3003f33f`, split toning and vignette from the character worlds `64e6e893`.
import {
  AgXToneMapping, BackSide, BlendMode, BoxGeometry, Color, DirectionalLight, Mesh, MeshBasicNodeMaterial, NormalBlending, PCFShadowMap,
  PMREMGenerator, RenderPipeline, Scene, SphereGeometry, TSL, UnsignedByteType, Vector3,
} from 'three/webgpu';
import { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { fxaa } from 'three/addons/tsl/display/FXAANode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';

const {
  densityFogFactor, dot, exp, floor, fog, Fn, fract, hash, length, luminance, max, mix, mrt, normalize, normalView, output, pass,
  positionLocal, pow, renderOutput, saturate, screenCoordinate, screenUV, smoothstep, time, uniform, vec2, vec3, vec4, velocity,
} = TSL;

// Shared starting point. A look lists only what it changes.
const BASE = {
  hour: 15, bearing: 0, cover: .35, overcast: 0, moon: .8, // sky. overcast 0 to 1 hides the sun behind an even grey layer
  haze: .0012,                                   // fog per metre
  exposure: .92, contrast: 1.24, saturation: 1.14, shadows: '#ffffff', lights: '#ffffff', // grade
  bloom: .1, threshold: 1.1, vignette: .12, grain: .012, contact: .7,
};

/** Outdoor looks set `hour`. Indoor looks set `studio`, the backdrop colour. */
export const looks = {
  morning: { hour: 7.4, cover: .5, haze: .003, shadows: '#dfe9ff', lights: '#fff2dc' },
  noon: { hour: 12.2, cover: .3 },
  afternoon: { hour: 15.2 },
  golden: { hour: 18.15, cover: .6, haze: .003, exposure: 1.12, bloom: .2, threshold: 1, shadows: '#cfdcff', lights: '#ffe9c8', saturation: 1.18, vignette: .24 },
  dusk: { hour: 18.95, cover: .6, haze: .004, exposure: 1.6, bloom: .2, shadows: '#cfdcff', vignette: .24 },
  night: { hour: 22, cover: .3, haze: .002, exposure: 2.6, contrast: 1.12, saturation: 1, bloom: .16, threshold: 1.2, shadows: '#cbd9ff', vignette: .28, grain: .02 },
  overcast: { hour: 13, overcast: 1, haze: .004, exposure: 1.02, contrast: 1.26, saturation: 1.05 },
  mist: { hour: 9.5, overcast: 1, haze: .035, exposure: 1.05, contrast: 1.16, saturation: .98, bloom: .14 },
  studio: { studio: '#cfcac1', key: 3.4, fill: .5, exposure: .9, contrast: 1.2, saturation: 1.12, bloom: .06, vignette: .2 },
  noir: { studio: '#17181b', key: 5.2, fill: .22, exposure: 1.05, contrast: 1.2, saturation: 1, bloom: .1, vignette: .34, grain: .02 },
};

// sun height, zenith, horizon, sun colour, sun strength, sky strength
const KEYS = [
  [-.2, '#0a1022', '#1b2338', '#ffb27a', 0, .06], [-.04, '#1f2f58', '#b9786a', '#ff9a5c', 0, .22],
  [.05, '#3a5a92', '#e6b48c', '#ffa766', 2.6, .5], [.2, '#2f66b2', '#cbd6dd', '#ffcf9a', 5.2, .85],
  [.6, '#235fb6', '#a9c8e2', '#ffeacb', 6.6, 1], [1, '#1f59b3', '#a2c5e3', '#fff3e0', 7, 1],
];
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));

function skyAt(sunHeight) {
  let k = 0;
  while (k < KEYS.length - 2 && sunHeight > KEYS[k + 1][0]) k++;
  const p = KEYS[k], q = KEYS[k + 1], f = clamp((sunHeight - p[0]) / (q[0] - p[0]));
  const colour = i => new Color(p[i]).lerp(new Color(q[i]), f), number = i => p[i] + (q[i] - p[i]) * f;
  return { zenith: colour(1), horizon: colour(2), glow: colour(3), sun: number(4), sky: number(5) };
}

const noise = Fn(([p]) => {
  const i = floor(p), f = fract(p), u = f.mul(f).mul(f.mul(-2).add(3));
  const h = (x, y) => hash(i.x.add(x).mul(127.1).add(i.y.add(y).mul(311.7)).add(5000));
  return mix(mix(h(0, 0), h(1, 0), u.x), mix(h(0, 1), h(1, 1), u.x), u.y);
});

/**
 * Light and finish a scene. Call `look.render()` instead of `renderer.render(scene, camera)`.
 *
 * @param {object} o
 * @param {import('three/webgpu').WebGPURenderer} o.renderer Create it with `antialias: false`, and call `init()` first.
 * @param {import('three/webgpu').Scene} o.scene
 * @param {import('three/webgpu').PerspectiveCamera} o.camera
 * @param {string|object} [o.look] A name from `looks`, or settings on top of one: `{ look: 'golden', bearing: 1 }`.
 * @param {[number, number, number]} [o.center] Middle of the area that gets sharp shadows.
 * @param {number} [o.radius] Size of that area in metres.
 * @param {number} [o.cascades] For large scenes: 3 shadow maps out to `far` metres around the camera instead.
 * @param {'high'|'low'} [o.quality] low drops contact shadow and uses a cheaper anti-aliasing.
 */
export function createLook({ renderer, scene, camera, look = 'afternoon', center = [0, 0, 0], radius = 12, cascades = 0, far = 300, quality = 'high' }) {
  const u = {
    zenith: uniform(new Color()), horizon: uniform(new Color()), glow: uniform(new Color()), toSun: uniform(new Vector3(0, 1, 0)),
    strength: uniform(1), sunPower: uniform(1), veil: uniform(1), dusk: uniform(1), cover: uniform(.35), overcast: uniform(0),
    indoor: uniform(0), backdrop: uniform(new Color()), haze: uniform(0), hazeColor: uniform(new Color()),
    exposure: uniform(1), contrast: uniform(1), saturation: uniform(1), shadows: uniform(new Color()), lights: uniform(new Color()),
    vignette: uniform(0), grain: uniform(0), contact: uniform(0),
  };

  // Sky
  const direction = normalize(positionLocal), toward = max(dot(direction, u.toSun), 0);
  const sky = (() => {
    const up = saturate(direction.y), base = mix(u.horizon, u.zenith, pow(up, .48)), low = exp(up.mul(-9));
    const p = vec2(direction.x, direction.z).div(direction.y.add(.12)).mul(1.5);
    const n = noise(p).mul(.5).add(noise(p.mul(2.3).add(7)).mul(.27)).add(noise(p.mul(5.1).add(3)).mul(.15)).add(noise(p.mul(11)).mul(.08));
    const edge = u.cover.oneMinus().mul(.6).add(.11), cloud = smoothstep(edge, edge.add(.28), n).mul(smoothstep(.02, .22, direction.y)).mul(.62);
    const lit = mix(u.horizon.mul(1.1), u.glow, u.dusk.mul(.35)).mul(1.12);
    const clear = mix(base, lit, cloud).add(u.glow.mul(pow(toward, 90).mul(.5).add(pow(toward, 8).mul(.16)).mul(u.sunPower)).mul(low.mul(.5).add(.6)));
    const grey = vec3(dot(u.horizon, vec3(.3, .5, .2))).mul(vec3(.97, 1, 1.03)).mul(mix(1.05, .78, up)).mul(n.sub(.5).mul(.22).add(1));
    return mix(mix(clear, grey, u.overcast), u.horizon.mul(.92), smoothstep(0, -.03, direction.y).mul(u.overcast.oneMinus())).mul(u.strength);
  })();
  const disc = vec3(1, .9, .7).mul(smoothstep(.99985, .99996, dot(direction, u.toSun))).mul(30).mul(u.sunPower).mul(u.overcast.oneMinus());
  const domeMaterial = new MeshBasicNodeMaterial({ side: BackSide, fog: false, depthWrite: false, depthTest: false });
  domeMaterial.colorNode = mix(sky.mul(u.veil).add(disc), u.backdrop, u.indoor);
  const dome = new Mesh(new SphereGeometry(1, 48, 24), domeMaterial);
  dome.name = 'look sky'; dome.frustumCulled = false; dome.renderOrder = -10; dome.raycast = () => {};
  dome.onBeforeRender = (_r, _s, eye) => { dome.position.setFromMatrixPosition(eye.matrixWorld); dome.scale.setScalar(Math.max(eye.near * 4, 1)); dome.updateMatrixWorld(); };

  // Reflections. Outdoors the light from below is sunlit ground, not sky. Indoors it is a room of soft boxes.
  const outside = new Scene(), outsideMaterial = new MeshBasicNodeMaterial({ side: BackSide, fog: false });
  outsideMaterial.colorNode = mix(mix(sky, vec3(dot(sky, vec3(.3, .5, .2))).mul(vec3(1.04, 1, .95)), .5),
    u.glow.mul(vec3(.3, .275, .235)).mul(u.sunPower.mul(.85).add(.15)).mul(u.strength), smoothstep(.03, -.12, direction.y));
  outside.add(new Mesh(new SphereGeometry(5, 48, 24), outsideMaterial));
  const inside = new Scene(), room = new MeshBasicNodeMaterial({ side: BackSide, fog: false }), box = new BoxGeometry();
  const fill = uniform(1), key = uniform(1); room.colorNode = u.backdrop.mul(fill).mul(.55);
  inside.add(new Mesh(new BoxGeometry(10, 6, 10), room));
  for (const [x, y, z, w, h, d, power] of [[-3.4, 2, 2.6, .1, 2.6, 2.6, 5], [4.4, .6, .5, .1, 3, 1, 3.2], [0, 2.8, -.5, 3.2, .1, 2.4, 3.4], [-1.6, .8, -4.6, .7, 3.4, .1, 3]]) {
    const panel = new MeshBasicNodeMaterial({ fog: false }); panel.colorNode = vec3(1, .985, .96).mul(power).mul(key);
    const mesh = new Mesh(box, panel); mesh.position.set(x, y, z); mesh.scale.set(w, h, d); inside.add(mesh);
  }
  const pmrem = new PMREMGenerator(renderer);
  let reflections;

  // Sun or key light
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = PCFShadowMap;
  const sun = new DirectionalLight('#ffffff', 4), middle = new Vector3(...center);
  sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.00012; sun.shadow.normalBias = .035; sun.shadow.radius = 1.6;
  const toLight = new Vector3(0, 1, 0); // the sun, or the moon after dark
  let csm;
  if (cascades) {
    csm = new CSMShadowNode(sun, { cascades, maxFar: far, mode: 'practical', lightMargin: 260 });
    csm.fade = true; sun.shadow.shadowNode = csm;
  }
  function aim() {
    const reach = cascades ? 300 : radius * 3;
    sun.target.position.copy(middle); sun.position.copy(toLight).multiplyScalar(reach).add(middle);
    if (!cascades) {
      Object.assign(sun.shadow.camera, { left: -radius, right: radius, top: radius, bottom: -radius, near: radius * .5, far: radius * 6 });
      sun.shadow.normalBias = radius * .0024; sun.shadow.camera.updateProjectionMatrix();
    }
    sun.target.updateMatrixWorld();
  }

  const before = { fogNode: scene.fogNode, environment: scene.environment, environmentIntensity: scene.environmentIntensity, toneMapping: renderer.toneMapping, exposure: renderer.toneMappingExposure };
  scene.add(dome, sun, sun.target);
  scene.fogNode = fog(u.hazeColor, densityFogFactor(u.haze));

  // Finish
  renderer.toneMapping = AgXToneMapping; renderer.toneMappingExposure = 1;
  const main = pass(scene, camera, { samples: 0 }), fine = quality !== 'low';
  let image = main.getTextureNode('output');
  if (fine) {
    // An object with `userData.overlay` (dust, smoke) leaves the normals and the motion of what is behind it alone, and veils its contact shadows
    const solid = uniform(1).onObjectUpdate(({ object }) => object.userData.overlay ? 0 : 1);
    const targets = mrt({ output, velocity: vec4(velocity, 0, solid), normal: vec4(normalView, solid), veil: vec4(solid.oneMinus(), 0, 0, mix(output.a, 1, solid)) });
    for (const name of ['velocity', 'normal', 'veil']) targets.setBlendMode(name, new BlendMode(NormalBlending));
    main.setMRT(targets); main.getTexture('veil').type = UnsignedByteType;
    image = main.getTextureNode('output');
    const depth = main.getTextureNode('depth'), shade = ao(depth, main.getTextureNode('normal'), camera);
    shade.resolutionScale = .5; shade.radius.value = clamp(radius * .1, .25, 1.4); shade.distanceExponent.value = 1.4; shade.thickness.value = 1.2;
    image = traa(image.mul(mix(1, shade.getTextureNode().r, u.contact.mul(main.getTextureNode('veil').r.oneMinus()))), depth, main.getTextureNode('velocity'), camera);
  }
  const glow = bloom(image, .1, .5, 1.1);
  const graded = (() => {
    const light = image.add(glow).rgb.mul(u.exposure);
    const film = renderOutput(vec4(light.mul(mix(u.shadows, u.lights, smoothstep(.02, .7, luminance(light)))), 1)).rgb;
    // The film curve alone looks flat, so add contrast around mid grey, then colour.
    const toned = mix(vec3(luminance(film)), film, u.saturation).sub(.44).mul(u.contrast).add(.44).clamp(0, 1);
    const corner = smoothstep(.28, .86, length(screenUV.sub(.5).mul(vec2(1.15, .95)))).mul(u.vignette).oneMinus();
    const speck = fract(fract(dot(screenCoordinate.xy.add(floor(time.mul(60)).mod(61).mul(5.588)), vec2(.06711056, .00583715))).mul(52.9829189)).sub(.5);
    return vec4(toned.mul(corner).add(speck.mul(u.grain)).clamp(0, 1), 1);
  })();
  const pipeline = new RenderPipeline(renderer);
  pipeline.outputColorTransform = false; pipeline.outputNode = fine ? graded : fxaa(graded);

  const api = {
    sun, dome, uniforms: u, pipeline,
    /** The settings in use. */
    settings: undefined,
    /** Lamps should be on when this is 1, off at 0. */
    lamps: 0,
    /**
     * Change the look at any time without a recompile: a name, or settings on top of the current look.
     * For a moving sun pass `{ hour }` each frame with `reflections: false`, and leave it out every second or so.
     */
    set(next, { reflections: refresh = true } = {}) {
      const { look: name, ...own } = typeof next === 'string' ? { look: next } : next;
      if (name && !looks[name]) throw new Error(`Unknown look "${name}". Use one of: ${Object.keys(looks).join(', ')}`);
      const s = api.settings = { ...(name || !api.settings ? { ...BASE, ...looks[name ?? 'afternoon'] } : api.settings), ...own };
      const indoor = Boolean(s.studio);
      let night;
      u.indoor.value = Number(indoor); u.cover.value = s.cover; u.overcast.value = indoor ? 0 : s.overcast;
      if (indoor) {
        u.toSun.value.set(-.62, .72, .55).applyAxisAngle(new Vector3(0, 1, 0), s.bearing).normalize();
        u.backdrop.value.set(s.studio); fill.value = s.fill / .62; key.value = s.fill / .62;
        sun.color.set('#fff6ea'); sun.intensity = s.key; toLight.copy(u.toSun.value); night = 0; api.lamps = 0;
        // The floor fades into the backdrop, whatever the size of the subject.
        u.haze.value = s.haze === BASE.haze ? .14 / radius : s.haze; u.hazeColor.value.copy(u.backdrop.value);
      } else {
        const t = (s.hour - 6) / 12.8 * Math.PI, v = u.toSun.value.set(Math.cos(t), Math.sin(t) * .92, .55);
        v.applyAxisAngle(new Vector3(0, 1, 0), s.bearing).normalize();
        const at = skyAt(v.y);
        u.zenith.value.copy(at.zenith); u.horizon.value.copy(at.horizon); u.glow.value.copy(at.glow); u.strength.value = at.sky;
        sun.color.copy(at.glow); sun.intensity = at.sun * (1 - .96 * s.overcast); toLight.copy(v);
        night = clamp((-.02 - v.y) / .16);
        if (night) {
          toLight.set(-.5, .62, .6).applyAxisAngle(new Vector3(0, 1, 0), s.bearing).normalize();
          sun.color.set('#9dbbff'); sun.intensity = s.moon * night * (1 - .9 * s.overcast);
        }
        u.sunPower.value = Math.min(1, at.sun / 3); u.dusk.value = clamp((v.y + .16) / .12);
        const shown = at.sky + (1 - u.dusk.value) * .38;
        u.veil.value = shown / at.sky; u.haze.value = s.haze;
        const grey = at.horizon.r * .3 + at.horizon.g * .5 + at.horizon.b * .2;
        u.hazeColor.value.copy(at.horizon).lerp(new Color(grey * .97, grey, grey * 1.03), s.overcast).multiplyScalar(shown * .92);
        api.lamps = 1 - clamp((v.y + .02) / .16);
      }
      for (const k of ['exposure', 'contrast', 'saturation', 'vignette', 'grain', 'contact']) u[k].value = s[k];
      u.shadows.value.set(s.shadows); u.lights.value.set(s.lights);
      glow.strength.value = s.bloom; glow.threshold.value = s.threshold;
      sun.visible = sun.intensity > .001; aim();
      if (refresh || !reflections) {
        const old = reflections;
        reflections = pmrem.fromScene(indoor ? inside : outside, indoor ? .02 : 0, .1, 20);
        scene.environment = reflections.texture; old?.dispose();
      }
      scene.environmentIntensity = indoor ? 1 : 1.2 + night * 1.2;
      return api;
    },
    /** Move the area with sharp shadows, for example to follow a character. */
    focus(point, size = radius) { middle.copy(point); radius = size; aim(); return api; },
    render() { pipeline.render(); },
    dispose() {
      scene.remove(dome, sun, sun.target);
      Object.assign(scene, { fogNode: before.fogNode, environment: before.environment, environmentIntensity: before.environmentIntensity });
      renderer.toneMapping = before.toneMapping; renderer.toneMappingExposure = before.exposure;
      reflections?.dispose(); pmrem.dispose(); pipeline.dispose(); csm?.dispose(); sun.dispose();
      outside.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); inside.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
      dome.geometry.dispose(); domeMaterial.dispose();
    },
  };
  return api.set(look);
}
