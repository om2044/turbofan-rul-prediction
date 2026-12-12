import { copyFile, mkdir, readFile, readdir } from 'node:fs/promises';
import { createHash } from 'node:crypto';

const manifest = JSON.parse(await readFile('assets/manifest.json', 'utf8'));
const models = ['baseline', 'grid-05', 'random-06'];
const assets = ['manifest.json', 'exemple-synthetique.csv'];
const pages = ['index.html', 'main.js', 'inference.js'];
const vendor = ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];
const licenses = ['ONNX-Runtime-LICENSE.txt', 'ONNX-Runtime-ThirdPartyNotices.txt'];
for (const id of models) {
  const { file, bytes, sha256 } = manifest.models[id];
  if (file !== id + '.onnx') throw new Error('Unexpected model filename');
  const body = await readFile('assets/' + file);
  if (body.length !== bytes || createHash('sha256').update(body).digest('hex') !== sha256) {
    throw new Error('Invalid model bytes: ' + file);
  }
  assets.push(file);
}
await mkdir('dist/models', { recursive: true });
await mkdir('dist/vendor', { recursive: true });
for (const [directory, expected] of [
  ['dist', [...pages, 'models', 'vendor']], ['dist/models', assets], ['dist/vendor', [...vendor, ...licenses]],
]) {
  const extra = (await readdir(directory)).filter(name => !expected.includes(name));
  if (extra.length) throw new Error('Unexpected files in ' + directory + ': ' + extra.join(', '));
}
for (const file of pages) await copyFile('probe/' + file, 'dist/' + file);
for (const file of assets) await copyFile('assets/' + file, 'dist/models/' + file);
for (const file of vendor) {
  await copyFile('node_modules/onnxruntime-web/dist/' + file, 'dist/vendor/' + file);
}
for (const file of licenses) {
  await copyFile(file, 'dist/vendor/' + file);
}
