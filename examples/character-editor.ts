import * as T from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ClothMesh, TetMesh, World } from 'three-avbd';
import { addCharacterPhysics, characterMaterial, cookCharacter, fitBoneProxies, type CharacterRecipe, type CharacterRegion } from 'three-avbd/cook';
import { maxBytes, readGeometryGLB } from '../src/cook/glb.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';
import { sampleRig } from './character-sample.ts';
import { paint } from './character-paint.ts';

const el = (id: string) => document.getElementById(id)!;
const button = (id: string) => el(id) as HTMLButtonElement;
const input = (id: string) => el(id) as HTMLInputElement;
const select = (id: string) => el(id) as HTMLSelectElement;
const stage = el('stage'), status = el('status'), panel = el('panel') as HTMLFieldSetElement;
const startup = startExample(status);
const say = (message: unknown) => { status.textContent = message instanceof Error ? message.message : String(message); };
const skin = select('skin'), kind = select('kind'), preset = select('preset'), bone = select('bone');
const material = (color: number) => new T.MeshStandardNodeMaterial({ color, roughness: .73, side: T.DoubleSide });
const presets = { rigid: ['metal','leather'], cloth: ['canvas','silk'], soft: ['foam','rubber'] };
const units: Record<string, string> = { friction: 'Friction', bending: 'Bend · N m', stretch: 'Stretch · N/m',
  youngs: 'Young’s · Pa', poisson: 'Poisson ratio', damping: 'Damping · s' };
function choices(target: HTMLSelectElement, values: string[]) {
  target.replaceChildren(...values.map(name => new Option(name, name)));
}
function dispose(group: T.Object3D) {
  group.traverse(m => {
    if (m instanceof T.Mesh || m instanceof T.Points) {
      m.geometry.dispose();
      for (const mat of [m.material].flat()) mat.dispose();
      if (m instanceof T.SkinnedMesh) m.skeleton.dispose();
    }
  });
  group.removeFromParent();
}

try {
  requireWebGpu();
  const adapter = await navigator.gpu.requestAdapter(), info = adapter?.info;
  const description = info && [info.vendor, info.architecture, info.device, info.description].join(' ').trim();
  if (!adapter || !description || info?.isFallbackAdapter || /swiftshader|llvmpipe|software|lavapipe|softpipe/i.test(description))
    throw new Error('A recognized hardware WebGPU adapter is required');
  const device = startup.own(await adapter.requestDevice({
    requiredLimits: { maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage },
  }), d => d.destroy());
  const renderer = startup.own(new T.WebGPURenderer({ device, antialias: true }), releaseRenderer);
  await renderer.init();
  if (!(renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend) throw new Error('Hardware WebGPU required');
  startup.guard(device.lost.then(loss => { if (!startup.stopped) throw new Error('Device lost: ' + loss.message); }));
  const canvas = renderer.domElement;
  stage.append(canvas);
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(38, 1, .01, 200);
  scene.background = new T.Color(0x131c27);
  const orbit = startup.own(new OrbitControls(camera, canvas), c => c.dispose());
  const light = new T.DirectionalLight(0xffe9ca, 2.5);
  light.position.set(-2, 5, -3);
  const rim = new T.DirectionalLight(0x93caff, 2.8);
  rim.position.set(2, 3, 4);
  const proxies = new T.Group();
  scene.add(proxies, light, rim, new T.HemisphereLight(0xf0f7ff, 0x8b96aa, 1.6));
  function resize() {
    const w = Math.max(stage.clientWidth, 1), h = Math.max(stage.clientHeight, 1);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    renderer.setSize(w, h, false);
  }
  const observer = startup.own(new ResizeObserver(resize), o => o.disconnect());
  observer.observe(stage);
  resize();

  let root: T.Object3D, recipe: CharacterRecipe, selected: T.Mesh | undefined;
  let meshes: T.Mesh[] = [], history: CharacterRegion[] = [];
  let markers: T.Points | undefined, mode = 'orbit', drawing: number | undefined;
  let active: { world: World; dispose(): void } | undefined;
  const current = () => recipe.regions.find(r => r.mesh === selected?.name);
  const body = () => root.getObjectByName(skin.value) as T.SkinnedMesh;
  const frame = () => {
    const box = new T.Box3().setFromObject(root);
    const radius = Math.max(.01, box.getSize(new T.Vector3()).length() * .5);
    box.getCenter(orbit.target);
    const distance = radius * 3.2 / Math.min(1, camera.aspect);
    camera.position.set(-.39, .16, -1).normalize().multiplyScalar(distance).add(orbit.target);
    camera.near = distance / 1000;
    camera.far = distance * 100;
    camera.updateProjectionMatrix();
    orbit.update();
  };
  button('frame').onclick = frame;

  function showProxies() {
    dispose(proxies);
    proxies.clear();
    scene.add(proxies);
    const fit = fitBoneProxies(body(), recipe.inset);
    for (const spec of fit.proxies) {
      const b = body().skeleton.bones[spec.bone];
      const a = new T.Vector3(), end = new T.Vector3();
      let radius: number;
      if ('capsule' in spec) {
        a.fromArray(spec.capsule.from);
        end.fromArray(spec.capsule.to);
        radius = spec.capsule.radius;
      } else {
        a.fromArray(spec.sphere.center!);
        end.copy(a);
        radius = spec.sphere.radius;
      }
      const length = a.distanceTo(end);
      const geo = length ? new T.CapsuleGeometry(radius, length, 3, 8) : new T.SphereGeometry(radius, 10, 7);
      const m = new T.Mesh(geo, new T.MeshBasicNodeMaterial({ color: 0x6ce4d6, wireframe: true, transparent: true,
        opacity: .42, depthTest: false, depthWrite: false }));
      m.position.copy(a).lerp(end, .5).applyMatrix4(b.matrixWorld);
      m.quaternion.setFromRotationMatrix(b.matrixWorld);
      if (length) m.quaternion.multiply(new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), end.sub(a).normalize()));
      proxies.add(m);
    }
    el('counts').textContent = fit.proxies.length + ' fitted proxies · ' + fit.skipped.length + ' bones skipped';
    el('fitValue').textContent = Math.round((recipe.inset ?? .85) * 100) + '%';
    proxies.visible = input('proxies').checked;
  }
  input('proxies').onchange = () => { proxies.visible = input('proxies').checked; };
  input('fit').oninput = () => { el('fitValue').textContent = input('fit').value + '%'; };
  input('fit').onchange = () => { recipe.inset = +input('fit').value / 100; showProxies(); };

  function tool(name: string) {
    drawing = undefined;
    mode = name;
    orbit.enabled = name === 'orbit';
    for (const id of ['orbit','paint','erase']) button(id).setAttribute('aria-pressed', String(id === name));
    el('cursor').hidden = true;
    el('hint').textContent = orbit.enabled ? 'Drag to orbit · Scroll to zoom' : 'Drag on the selected mesh · Hold Alt to orbit';
  }
  for (const id of ['orbit','paint','erase']) button(id).onclick = () => tool(id);
  function labels() {
    el('sizeValue').textContent = input('size').value + ' cm';
    el('weightValue').textContent = input('weight').value === '100' ? 'Pin' : input('weight').value + '%';
  }
  input('size').oninput = input('weight').oninput = labels;
  labels();
  function dots() {
    if (markers) dispose(markers);
    markers = undefined;
    const r = current();
    if (!selected || !r || r.kind === 'rigid') return;
    const pos: number[] = [], colors: number[] = [], p = selected.geometry.attributes.position;
    const v = new T.Vector3(), c = new T.Color();
    for (const pin of r.pins) for (const i of pin.vertices) {
      v.fromBufferAttribute(p, i).applyMatrix4(selected.matrixWorld).toArray(pos, pos.length);
      c.set(pin.bone === bone.value ? 0xffc45f : 0x84d5ff).multiplyScalar(.3 + .7 * (pin.weight ?? 1)).toArray(colors, colors.length);
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
    if (pos.length) {
      markers = new T.Points(geometry, new T.PointsNodeMaterial({ vertexColors: true, size: 8, sizeAttenuation: false, depthTest: false, depthWrite: false, transparent: true }));
      markers.renderOrder = 10;
      scene.add(markers);
    }
    el('summary').textContent = pos.length / 3 + ' vertices · Gold marks the active bone. Lower weights follow with a spring.';
    button('undo').disabled = !history.length;
  }
  function updateRegion(next?: CharacterRegion) {
    recipe.regions = recipe.regions.filter(r => r.mesh !== selected?.name);
    if (next) recipe.regions.push(next);
  }
  function remember() {
    history.push(structuredClone(current()!));
    if (history.length > 20) history.shift();
  }
  button('undo').onclick = () => {
    const r = current(), prior = history.pop();
    if (r && prior && r.kind !== 'rigid' && prior.kind !== 'rigid') { r.pins = prior.pins; dots(); }
  };
  button('clear').onclick = () => {
    const r = current();
    if (r && r.kind !== 'rigid') { remember(); r.pins = []; dots(); }
  };
  function settings(keepBone = false) {
    const r = current();
    kind.value = r?.kind ?? 'off';
    el('enabled').hidden = !r;
    el('settings').hidden = !selected;
    if (!r) return;
    choices(preset, presets[r.kind]);
    preset.value = r.preset;
    el('brush').hidden = r.kind === 'rigid';
    if (!keepBone) bone.value = r.kind === 'rigid' ? r.bone : r.pins[0]?.bone ?? bone.options[0].value;
    const fields = el('params');
    fields.replaceChildren();
    for (const [key, value] of Object.entries(characterMaterial(r))) {
      const label = document.createElement('label'), field = document.createElement('input');
      field.type = 'number'; field.step = 'any'; field.value = String(value);
      field.onchange = () => {
        const previous = r.material;
        r.material = { ...previous, [key]: field.valueAsNumber };
        try { characterMaterial(r); say('Material updated'); }
        catch (e) { r.material = previous; field.value = String(Reflect.get(characterMaterial(r), key)); say(e); }
      };
      label.append(units[key] ?? (r.kind === 'cloth' ? 'Density · kg/m²' : 'Density · kg/m³'), field);
      fields.append(label);
    }
  }
  function choose(mesh?: T.Mesh) {
    selected = mesh;
    history = [];
    tool('orbit');
    el('regions').replaceChildren();
    for (const m of meshes) {
      const row = document.createElement('button'), tag = document.createElement('span');
      tag.textContent = recipe.regions.find(r => r.mesh === m.name)?.kind ?? 'off';
      row.append(m.name, tag);
      row.setAttribute('aria-pressed', String(m === selected));
      row.onclick = () => choose(m);
      el('regions').append(row);
      (m.material as T.MeshStandardNodeMaterial).color.set(m === selected ? 0xe2704e : 0x6a91ad);
    }
    settings();
    dots();
  }
  kind.onchange = () => {
    const mesh = selected!.name;
    const prev = current();
    const pins = prev && prev.kind !== 'rigid' ? prev.pins : [];
    if (prev && pins.length && (kind.value === 'off' || kind.value === 'rigid') &&
        !confirm('Changing this region will discard its painted attachments. Continue?')) {
      kind.value = prev.kind;
      return;
    }
    updateRegion(kind.value === 'rigid' ? { mesh, kind: 'rigid', bone: bone.value, preset: 'metal' } :
      kind.value === 'cloth' ? { mesh, kind: 'cloth', pins, preset: 'canvas' } :
      kind.value === 'soft' ? { mesh, kind: 'soft', pins, preset: 'foam' } : undefined);
    choose(selected);
  };
  preset.onchange = () => {
    const r = current()!;
    r.preset = preset.value as CharacterRegion['preset'];
    delete r.material;
    settings(true); dots();
  };
  bone.onchange = () => {
    const r = current()!;
    if (r.kind === 'rigid') r.bone = bone.value;
    else dots();
  };

  const ray = new T.Raycaster();
  function stroke(e: PointerEvent) {
    if (mode === 'orbit' || !selected || active || e.altKey) return;
    const box = canvas.getBoundingClientRect();
    const x = e.clientX - box.left, y = e.clientY - box.top;
    const cursor = el('cursor');
    ray.setFromCamera(new T.Vector2(2 * x / box.width - 1, 1 - 2 * y / box.height), camera);
    const hit = ray.intersectObject(selected, false)[0];
    cursor.hidden = !hit;
    if (!hit) return;
    const radius = +input('size').value / 100;
    const diameter = radius * box.height / (-hit.point.clone().applyMatrix4(camera.matrixWorldInverse).z * Math.tan(camera.fov * Math.PI / 360));
    Object.assign(cursor.style, { left: x + 'px', top: y + 'px', width: diameter + 'px', height: diameter + 'px' });
    const r = current();
    if (drawing !== e.pointerId || !r || r.kind === 'rigid') return;
    r.pins = paint(selected, r.pins, selected.worldToLocal(hit.point), radius, bone.value, mode === 'erase' ? 0 : +input('weight').value / 100);
    dots();
  }
  canvas.addEventListener('pointerdown', e => {
    if (e.altKey) { orbit.enabled = true; return; }
    if (mode === 'orbit' || e.button !== 0 || drawing !== undefined || panel.disabled) return;
    remember();
    drawing = e.pointerId;
    canvas.setPointerCapture(e.pointerId);
    stroke(e);
  }, true);
  canvas.addEventListener('pointermove', stroke);
  canvas.addEventListener('pointerleave', () => { el('cursor').hidden = true; });
  for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(event, () => {
    drawing = undefined;
    orbit.enabled = mode === 'orbit';
  });

  function applyRecipe(next: CharacterRecipe) {
    recipe = next;
    skin.value = next.skin;
    choices(bone, body().skeleton.bones.map(b => b.name));
    input('fit').value = String((next.inset ?? .85) * 100);
    showProxies();
    choose(meshes.find(m => m.name === next.regions[0]?.mesh) ?? meshes[0]);
  }
  skin.onchange = () => {
    if (recipe.regions.length && !confirm('Changing skin clears region settings. Continue?')) {
      skin.value = recipe.skin;
      return;
    }
    applyRecipe({ skin: skin.value, regions: [] });
  };
  function open(next: T.Object3D, name: string, initial?: CharacterRecipe) {
    next.updateWorldMatrix(true, true);
    const skins: T.SkinnedMesh[] = [], parts: T.Mesh[] = [];
    next.traverse(m => {
      if (m instanceof T.SkinnedMesh) skins.push(m);
      else if (m instanceof T.Mesh) parts.push(m);
    });
    if (!skins.length || !parts.length) throw new Error('Choose a rig with a skinned body and separate unskinned regions');
    const all = [...skins, ...parts];
    if (all.some(m => !m.name) || new Set(all.map(m => m.name)).size !== all.length) throw new Error('Name each mesh uniquely');
    for (const s of skins) cookCharacter(next, { skin: s.name, regions: [] });
    if (initial) cookCharacter(next, initial);
    for (const m of all) {
      for (const mat of [m.material].flat()) mat.dispose();
      m.material = material(m instanceof T.SkinnedMesh ? 0x9facb9 : 0x6a91ad);
    }
    if (root) dispose(root);
    root = next;
    scene.add(root);
    meshes = parts;
    choices(skin, skins.map(s => s.name));
    applyRecipe(initial ?? { skin: skins[0].name, regions: [] });
    frame();
    el('model').textContent = name + ' · ' + parts.length + ' regions';
    say('Select a region to edit. Paint attachments on cloth or a soft cage.');
  }
  function sample() {
    const rig = sampleRig();
    open(rig.root, 'Pilot suit', rig.recipe);
  }
  function lock(busy: boolean) {
    panel.disabled = busy || !!active;
    button('preview').disabled = busy;
    button('export').disabled = busy || !!active;
  }
  button('sample').onclick = () => {
    if (confirm('Replace the current rig and settings with the sample?')) sample();
  };
  button('open').onclick = () => input('file').click();
  button('load').onclick = () => input('json').click();
  for (const id of ['file', 'json']) input(id).onchange = async () => {
    const file = input(id).files?.[0];
    input(id).value = '';
    if (!file) return;
    lock(true);
    try {
      if (file.size > maxBytes) throw new Error('Local files must be 16 MiB or smaller');
      if (!confirm('Replace the current ' + (id === 'file' ? 'rig and settings' : 'recipe') + '?')) return;
      if (id === 'file') {
        const model = await readGeometryGLB(await file.arrayBuffer(), true);
        if (startup.stopped) { model.dispose(); return; }
        try { open(model.root, file.name); } catch (e) { model.dispose(); throw e; }
      } else {
        const next = JSON.parse(await file.text());
        cookCharacter(root, next);
        applyRecipe(next);
        say('Recipe loaded');
      }
    } catch (e) { say(e); } finally { if (!startup.stopped) lock(false); }
  };
  function download(physics: boolean) {
    try {
      const cooked = cookCharacter(root, recipe);
      const data = physics ? cooked : recipe;
      const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
      const a = document.createElement('a');
      a.href = url;
      a.download = physics ? 'character.physics.json' : 'character.recipe.json';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      say(physics ? 'Physics asset exported' : 'Recipe saved');
    } catch (e) { say(e); }
  }
  button('save').onclick = () => download(false);
  button('export').onclick = () => download(true);
  button('preview').onclick = async () => {
    if (active) {
      active.dispose(); active = undefined;
      button('preview').textContent = 'Simulate';
      lock(false);
      say('Rest pose restored');
      return;
    }
    lock(true);
    tool('orbit');
    let world: World | undefined;
    const group = new T.Group(), hidden: T.Mesh[] = [];
    const reset = () => {
      for (const m of hidden) m.visible = true;
      if (markers) markers.visible = true;
      dispose(group);
      world?.destroy();
    };
    try {
      const asset = cookCharacter(root, recipe);
      const count = asset.regions.reduce((n, r) => n + (r.kind === 'rigid' ? 0 : r.kind === 'soft' ? r.masses.length :
        (root.getObjectByName(r.mesh) as T.Mesh).geometry.attributes.position.count), 0);
      if (count > 8192) throw new Error('Use at most 8,192 simulation vertices for the live preview');
      world = await World.create({ renderer, dt: 1 / 120, maxBodies: asset.proxies.length + asset.regions.length + 1,
        maxTargets: body().skeleton.bones.length, maxParticles: count, ...(count ? { particlePairMarginFraction: .1 } : {}) });
      if (startup.stopped) { reset(); return; }
      const actor = addCharacterPhysics(world, root, asset);
      for (const [name, cloth] of actor.cloth) {
        hidden.push(root.getObjectByName(name) as T.Mesh);
        group.add(new ClothMesh(world, cloth, { material: material(0xe2704e) }));
      }
      for (const [name, tet] of actor.soft) {
        hidden.push(root.getObjectByName(name) as T.Mesh);
        group.add(new TetMesh(world, tet, { material: material(0x6a91ad) }));
      }
      for (const m of hidden) m.visible = false;
      if (markers) markers.visible = false;
      scene.add(group);
      active = { world, dispose: reset };
      button('preview').textContent = 'Stop & reset';
      say('Live gravity preview · Static skeleton · 120 Hz');
    } catch (e) { reset(); say(e); }
    finally { if (!startup.stopped) lock(false); }
  };
  startup.own(scene, () => { active?.dispose(); dispose(scene); });
  sample();
  lock(false);
  let last = 0;
  await startup.animate(renderer, time => {
    if (active) active.world.update(Math.min(.05, (time - last) / 1000));
    last = time;
    renderer.render(scene, camera);
  });
} catch (e) { await startup.fail(e); }
