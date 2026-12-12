import * as ort from './vendor/ort.wasm.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
const assets = new URL('./models/', import.meta.url);
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
export const maxCsvBytes = 5 * 1024 * 1024;

export async function loadManifest() {
  const response = await fetch(new URL('manifest.json', assets));
  if (!response.ok) throw new Error('Le manifeste des modèles est indisponible.');
  const manifest = await response.json();
  const { input, output, window, features, scaler } = manifest;
  if (manifest.schema_version !== 1 || window !== 30 || !Array.isArray(features) || features.length !== 14
      || input.name !== 'window' || input.type !== 'float32' || String(input.shape) !== '1,30,14'
      || output.name !== 'rul' || output.type !== 'float32' || String(output.shape) !== '1'
      || scaler.mean.length !== 14 || scaler.scale.length !== 14
      || !scaler.mean.every(Number.isFinite) || !scaler.scale.every(value => Number.isFinite(value) && value > 0)) {
    throw new Error('Le manifeste est incompatible avec ce prototype.');
  }
  return manifest;
}

export function parseCsv(source, manifest) {
  const lines = source.replace(/^\uFEFF/, '').trim().split(/\r?\n/);
  const columns = lines.shift().split(',').map(cell => cell.trim());
  const expected = ['cycle', ...manifest.features];
  if (columns.length !== expected.length || !expected.every(name => columns.includes(name))) {
    throw new Error('Colonnes attendues : ' + expected.join(', '));
  }
  if (lines.length < manifest.window) throw new Error('Il faut au moins 30 cycles consécutifs.');
  const positions = expected.map(name => columns.indexOf(name));
  const rows = [];
  let previous;
  for (const [index, line] of lines.entries()) {
    const cells = line.split(',').map(cell => cell.trim());
    if (cells.length !== positions.length || !cells.every(cell => decimal.test(cell) && Number.isFinite(Number(cell)))) {
      throw new Error('Valeur numérique invalide à la ligne ' + (index + 2) + '.');
    }
    const cycle = Number(cells[positions[0]]);
    if (!Number.isSafeInteger(cycle) || cycle < 1 || (previous !== undefined && cycle !== previous + 1)) {
      throw new Error('Cycles invalides ou discontinus à la ligne ' + (index + 2) + '.');
    }
    previous = cycle;
    if (index >= lines.length - manifest.window) {
      rows.push(positions.slice(1).map(position => Number(cells[position])));
    }
  }
  return { rows, terminalCycle: previous };
}

export function standardize(rows, manifest) {
  const { window, features, scaler } = manifest;
  if (rows.length !== window || !rows.every(row => row.length === features.length)) {
    throw new Error('Dimensions invalides pour la fenêtre.');
  }
  const tensor = Float32Array.from(rows.flatMap(row => row.map((value, index) =>
    (value - scaler.mean[index]) / scaler.scale[index])));
  if (!tensor.every(Number.isFinite)) throw new Error('Valeur hors plage après standardisation.');
  return tensor;
}

export async function openModel(manifest, modelId) {
  const model = Object.hasOwn(manifest.models, modelId) && manifest.models[modelId];
  if (!model) throw new Error('Modèle inconnu.');
  return ort.InferenceSession.create(new URL(model.file, assets).href, { executionProviders: ['wasm'] });
}

export async function predict(session, manifest, tensor) {
  const input = new ort.Tensor('float32', tensor, manifest.input.shape);
  const result = await session.run({ [manifest.input.name]: input }, [manifest.output.name]);
  const values = result[manifest.output.name].data;
  if (values.length !== 1 || !Number.isFinite(values[0])) throw new Error('Sortie ONNX invalide.');
  return values[0];
}
