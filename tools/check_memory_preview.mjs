// Test the embedded Wasm with the same dry input on both engines.
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

function openPage(path) {
  const page = readFileSync(path, 'utf8');
  const blobs = [...page.matchAll(/decode\('([A-Za-z0-9+/=]+)'\)/g)].map(m => Buffer.from(m[1], 'base64'));
  assert.equal(blobs.length, 2);
  const bank = JSON.parse(page.match(/const bank=(.*);/)[1]);
  const wasm = new WebAssembly.Instance(new WebAssembly.Module(blobs[0])).exports;
  return { bank, wasm, dry: blobs[1] };
}

const local = openPage(process.argv[2] ?? 'zig-out/R2.html');
const host = process.argv[3] && openPage(process.argv[3]);
if (host) assert.deepEqual(local.bank, host.bank);
assert.equal(local.dry.length, 48000 * 4 * 4);

function run(wasm, controls, block) {
  wasm.start();
  const params = new Float32Array(wasm.memory.buffer, wasm.controls(), 15);
  const data = new Float32Array(wasm.memory.buffer, wasm.audio(), 2048);
  const output = new Float32Array(local.dry.length / 2);
  params.set(controls);
  let changed = false;
  for (let offset = 0; offset < output.length / 2;) {
    // Hold after one second for Listen presets.
    if (params[0] === 1 && offset >= 48000) params[0] = 2;
    const stop = offset < 48000 ? 48000 : output.length / 2;
    const n = Math.min(block, stop - offset);
    for (let i = 0; i < n; i++) {
      data[i] = local.dry.readInt16LE((offset+i)*4) / 32768;
      data[1024+i] = local.dry.readInt16LE((offset+i)*4+2) / 32768;
    }
    wasm.render(n, 120);
    for (let i = 0; i < n; i++) {
      assert.ok(Number.isFinite(data[i]) && Number.isFinite(data[1024+i]));
      output[2*(offset+i)] = data[i];
      output[2*(offset+i)+1] = data[1024+i];
      if (Math.abs(data[i] - local.dry.readInt16LE((offset+i)*4)/32768) > 1e-4) changed = true;
    }
    offset += n;
  }
  assert.ok(changed, 'Effect never departed from dry input');
  params[0] = 0;
  data.fill(0);
  wasm.render(128, 120);
  assert.ok(data.every(x => x === 0));
  return output;
}

for (const [name, controls] of Object.entries(local.bank)) {
  const expected = run(local.wasm, controls, 128);
  assert.deepEqual(run(local.wasm, controls, 37), expected, name + ' block size mismatch');
  if (host) assert.deepEqual(run(host.wasm, controls, 128), expected, name + ' host mismatch');
  console.log(name, host ? 'OK, matches Symbiosis' : 'OK');
}
