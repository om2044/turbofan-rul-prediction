import { loadManifest, maxCsvBytes, openModel, parseCsv, predict, standardize } from './inference.js';

const model = document.querySelector('#model');
const csv = document.querySelector('#csv');
const run = document.querySelector('#run');
const example = document.querySelector('#example');
const status = document.querySelector('#status');

let manifest;
let session;
let loadedModel;
let busy = false;

async function evaluate(loadText, source) {
  if (busy) return;
  busy = true;
  for (const control of [model, csv, run, example]) control.disabled = true;
  status.textContent = 'Calcul en cours…';
  try {
    const { rows, terminalCycle } = parseCsv(await loadText(), manifest);
    const tensor = standardize(rows, manifest);
    if (loadedModel !== model.value) {
      if (session) await session.release();
      session = undefined;
      loadedModel = undefined;
      session = await openModel(manifest, model.value);
      loadedModel = model.value;
    }
    const result = await predict(session, manifest, tensor);
    const cycles = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 4 }).format(result);
    status.textContent = source + ' · cycle ' + terminalCycle + ' · RUL estimée ' + cycles + ' cycles';
  } catch (error) {
    status.textContent = error.message;
  } finally {
    busy = false;
    for (const control of [model, csv, example]) control.disabled = false;
    run.disabled = !csv.files.length;
  }
}

csv.addEventListener('change', () => { run.disabled = !manifest || !csv.files.length; });
run.addEventListener('click', () => evaluate(() => {
  const file = csv.files[0];
  if (!file || file.size > maxCsvBytes) throw new Error('Choisir un fichier CSV de 5 Mio maximum.');
  return file.text();
}, 'CSV local'));
example.addEventListener('click', () => evaluate(async () => {
  const response = await fetch(new URL('./models/exemple-synthetique.csv', import.meta.url));
  if (!response.ok) throw new Error('Exemple synthétique indisponible.');
  return response.text();
}, 'Exemple synthétique'));

try {
  manifest = await loadManifest();
  status.textContent = 'Choisir un CSV ou lancer l’exemple synthétique.';
  example.disabled = false;
  run.disabled = !csv.files.length;
} catch (error) {
  status.textContent = error.message;
}
