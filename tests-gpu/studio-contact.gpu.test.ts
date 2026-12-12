// Compare cloth samples with the whole animated skin, including covered
// triangles. Ray parity is diagnostic on folded surfaces.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Vector3 } from 'three/webgpu';
import { readStudio } from '../examples/studio-skin.ts';
import { studioContact } from '../examples/studio-contact.ts';
import { runwayDance } from '../examples/runway-dance.ts';
import { runwaySkin } from '../examples/runway-skin.ts';
import { buildRunway, DEFAULTS, WORLD, worldOptions } from '../examples/fashion-runway-scene.ts';
import { check, worstStart } from './fashion-runway-check.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

function insideCount(verts: Vector3[], index: Uint32Array, cloth: Float32Array) {
  const bins = new Map<number,number[]>();
  const cell = (y:number) => Math.floor(y*50);
  for (let i=0;i<index.length;i+=3) {
    const a=verts[index[i]], b=verts[index[i+1]], c=verts[index[i+2]];
    for (let y=cell(Math.min(a.y,b.y,c.y));y<=cell(Math.max(a.y,b.y,c.y));y++) {
      for (let z=cell(Math.min(a.z,b.z,c.z));z<=cell(Math.max(a.z,b.z,c.z));z++) {
        const key=y*65536+z;
        if (!bins.has(key)) bins.set(key,[]);
        bins.get(key)!.push(i);
      }
    }
  }
  let inside=0;
  for (let j=0;j<cloth.length;j+=3) {
    const x=cloth[j], y=cloth[j+1], z=cloth[j+2];
    let hits=0;
    for (const i of bins.get(cell(y)*65536+cell(z)) ?? []) {
      const a=verts[index[i]], b=verts[index[i+1]], c=verts[index[i+2]];
      const by=b.y-a.y, bz=b.z-a.z, cy=c.y-a.y, cz=c.z-a.z;
      const det=by*cz-bz*cy;
      if (Math.abs(det)<1e-14) continue;
      const u=((y-a.y)*cz-(z-a.z)*cy)/det, v=(by*(z-a.z)-bz*(y-a.y))/det;
      if (u>=0 && v>=0 && u+v<=1 && a.x+u*(b.x-a.x)+v*(c.x-a.x)>x) hits++;
    }
    inside+=hits%2;
  }
  return inside;
}

// Run the complete wardrobe on demand. Keep both landing looks and the original shorts in routine checks.
const looks = process.env.AVBD_CHECK_WARDROBE === '1'
  ? (['shirt','coat','trousers','dress','shorts','skirt','cape'] as const).flatMap(outfit =>
    ['female','male'].map(sex => ({sex,outfit})))
  : [{sex:'female',outfit:'dress'}, {sex:'male',outfit:'shorts'}, {sex:'male',outfit:'trousers'}] as const;
for (const {sex,outfit} of looks) gpuTest('studio runway '+sex+' '+outfit, async device => {
  const file = await readFile(new URL('../public/mannequins/'+sex+'-hero.glb',import.meta.url));
  const model = readStudio((await new GLTFLoader().parseAsync(Uint8Array.from(file).buffer,'')).scene);
  const motion = process.env.AVBD_RUNWAY_MOTION;
  const clip = motion && await new GLTFLoader().parseAsync(Uint8Array.from(await readFile(motion)).buffer,'');
  const dance = clip ? runwayDance(clip.scene,clip.animations[0]) : undefined;
  const options = { ...DEFAULTS, fabric:sex === "male" && outfit === "trousers" ? "linen" as const : DEFAULTS.fabric, dance, fit:studioContact(model), outfit, accessories:[] };
  const world = await World.create({ device,...worldOptions(options) });
  try {
    const run = buildRunway(world,options);
    const mesh = runwaySkin(model,run.skeleton).meshes[0];
    const worst = worstStart(), inside:number[]=[];
    const verts = Array.from({length:model.positions.length/3},()=>new Vector3());
    try {
      // Include the ease-in and a full cycle, including the loop boundary.
      const steps = clip ? Math.ceil((.65 + clip.animations[0].duration) / WORLD.dt / 6)*6 : 360;
      for (let i=0;i<=steps;i++) {
        if (i) { run.frame(WORLD.dt); world.update(WORLD.dt); }
        if (i%6) continue;
        await world.read();
        check(run,worst);
        assert.equal(worst.bad,0);
        verts.forEach((v,k)=>mesh.getVertexPosition(k,v));
        inside.push(insideCount(verts,model.index,run.cloth.set.positions));
      }
      const { overflowSteps } = await world.readContactStorage();
      console.log({ outfit, sex, particles:run.cloth.set.count, inside, worst, overflowSteps });
      // Small-sample regression guard, not a continuous collision claim.
      assert.equal(inside[0],0);
      assert.ok(Math.max(...inside) < run.cloth.set.count*.01, 'over 1% of cloth inside the animated surface');
      assert.equal(overflowSteps,0);
      assert.equal(world.error,null);
      assert.ok(worst.deepest < .01);
      assert.ok(worst.stretch < 1.10);
      assert.ok(worst.farthest < 1.60);
    } finally {
      mesh.geometry.dispose();
      mesh.material.dispose();
      run.skeleton.dispose();
      run.geometry.dispose();
    }
  } finally { world.destroy(); }
});
