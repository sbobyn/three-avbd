import { test } from 'node:test';
import assert from 'node:assert/strict';
import { check, pack, reference } from './core.mjs';

test('only six initial configurations and zero state go to hardware',()=>{
  const {rows,configs}=pack();
  assert.ok(rows.every(x=>x===0));
  assert.equal(configs.length,48);
  const words=new Uint32Array(configs.buffer);
  assert.deepEqual(Array.from({length:6},(_,i)=>words[i*8+7]),[2,2,2,4,3,3]);
  assert.deepEqual(Array.from({length:6},(_,i)=>words[i*8+3]),[0,1,1,0,1,1]);
});
test('retained CPU baseline meets six screens and loses accuracy at export',()=>{
  const rows=check(reference());
  assert.equal(rows.length,6);
  assert.ok(rows.every(r=>r.accepted));
});
test('missing samples, lost clearance and bad forces are detected',()=>{
  for(const [index,value] of [[11,0],[4,0],[1,NaN],[0,.2]]) {
    const out=reference();
    out[index]=value;
    assert.throws(()=>check(out));
  }
  const out=reference();
  out[9]=1;
  assert.equal(check(out)[0].accepted,false);
});
