// Checks src/reference.ts against the Python package (see gen_reference.py).

import fs from 'node:fs';

import { trimSilence, upsample2x } from '../src/reference.ts';

const SR = 24_000;

function clip([lead, voiced, tail]) {
  const start = Math.trunc(lead * SR);
  const n = Math.trunc(voiced * SR);
  const wav = new Float32Array(start + n + Math.trunc(tail * SR));
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    wav[start + i] = (0.4 * Math.sin(2 * Math.PI * 220 * t)
      + 0.2 * Math.sin(2 * Math.PI * 3100 * t)) * Math.exp(-2 * t);
  }
  return wav;
}

const cases = JSON.parse(fs.readFileSync(new URL('./reference.json', import.meta.url)));
let failed = 0;
for (const want of cases) {
  const up = upsample2x(clip(want.clip));
  const out = trimSilence(up);
  const worst = Math.max(0, ...want.samples.map((x, i) => Math.abs(x - out[i * 401])));
  const ok = up.length === want.upsampled && out.length === want.trimmed && worst < 1e-6;
  if (!ok) {
    failed++;
    console.error(`${want.clip}: ${up.length}/${want.upsampled} upsampled, `
      + `${out.length}/${want.trimmed} trimmed, off by ${worst}`);
  }
}
console.log(`${cases.length - failed}/${cases.length} clips match the Python package`);
process.exit(failed ? 1 : 0);
