import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { extname } from 'node:path';
import { test } from 'node:test';
import { chromium } from 'playwright-core';

const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.wasm': 'application/wasm', '.json': 'application/json', '.csv': 'text/csv' };

test('Chromium WASM, comparaison des trois modèles et import local', { timeout: 60_000 }, async () => {
  const fixture = JSON.parse(await readFile('evidence/fixtures.json', 'utf8'));
  const example = await readFile('assets/exemple-synthetique.csv');
  const server = createServer(async (request, response) => {
    const match = request.url.match(/^\/demo\/((?:[a-zA-Z0-9_-]+\/)*[a-zA-Z0-9_.-]*)(?:\?.*)?$/);
    if (!match || match[1].split('/').some(part => part === '.' || part === '..')) {
      response.writeHead(404).end();
      return;
    }
    const path = 'dist/' + (match[1] || 'index.html');
    try {
      const bytes = await readFile(path);
      response.writeHead(200, { 'Content-Type': types[extname(path)] || 'application/octet-stream' }).end(bytes);
    } catch {
      response.writeHead(404).end();
    }
  }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  const origin = 'http://127.0.0.1:' + server.address().port;
  let browser;
  try {
    const executablePath = process.env.RUL_BROWSER_PATH;
    browser = await chromium.launch(executablePath ? { executablePath } : { channel: 'msedge' });
    const page = await browser.newPage();
    const requests = [], errors = [];
    page.on('request', request => requests.push({ url: request.url(), method: request.method() }));
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(origin + '/demo/');

    const evidence = await page.evaluate(async fixture => {
      const { loadManifest, openModel, predict, standardize } = await import('./inference.js');
      const manifest = await loadManifest();
      const inputs = fixture.cases.map(({ rows }) => standardize(rows, manifest));
      const maxTensorError = Math.max(...inputs.flatMap((array, i) =>
        Array.from(array, (value, j) => Math.abs(value - fixture.cases[i].tensor[j]))));
      const results = {};
      for (const id of Object.keys(manifest.models)) {
        const started = performance.now();
        const session = await openModel(manifest, id);
        const create_ms = performance.now() - started;
        try {
          const predictions = [];
          for (const input of inputs) predictions.push(await predict(session, manifest, input));
          for (let i = 0; i < 15; i++) await predict(session, manifest, inputs[i % inputs.length]);
          const timings = [];
          for (let i = 0; i < 120; i++) {
            const start = performance.now();
            await predict(session, manifest, inputs[i % inputs.length]);
            timings.push(performance.now() - start);
          }
          timings.sort((left, right) => left - right);
          results[id] = { create_ms, median_ms: (timings[59] + timings[60]) / 2, p95_ms: timings[113], predictions };
        } finally {
          await session.release();
        }
      }
      return { crossOriginIsolated, max_tensor_error: maxTensorError, models: results };
    }, fixture);

    const { models, max_tensor_error, crossOriginIsolated } = evidence;
    assert.equal(max_tensor_error, 0);
    assert.equal(crossOriginIsolated, false);
    for (const [id, result] of Object.entries(models)) {
      for (const runtime of ['pytorch_cpu', 'onnx_cpu']) {
        const reference = fixture.predictions[id][runtime];
        const maxError = Math.max(...result.predictions.map((value, i) => Math.abs(value - reference[i])));
        result['max_abs_vs_' + runtime] = maxError;
        assert.ok(maxError <= fixture.atol_cycles, id + ' vs ' + runtime + ': ' + maxError);
      }
    }
    const status = page.locator('#status');
    async function waitForText(text) {
      await page.waitForFunction(expected => document.querySelector('#status').textContent.includes(expected), text);
    }
    for (const id of Object.keys(models)) {
      await page.selectOption('#model', id);
      await page.click('#example');
      await waitForText('Exemple synthétique · cycle 30');
      const expected = Intl.NumberFormat('fr-FR', { maximumFractionDigits: 4 }).format(models[id].predictions[4]);
      assert.ok((await status.textContent()).includes('RUL estimée ' + expected + ' cycles'));
    }
    const csv = page.locator('#csv');
    const rows = example.toString('utf8').trim().split(/\r?\n/);
    const first = rows[1].replace(/^1,/, '101,');
    const shifted = rows.slice(1).map((line, i) => line.replace(/^\d+,/, (i + 102) + ','));
    const longer = Buffer.from([rows[0], first, ...shifted].join('\r\n'));
    await csv.setInputFiles({ name: 'local.csv', mimeType: 'text/csv', buffer: longer });
    await page.click('#run');
    await waitForText('CSV local · cycle 131');
    const expected = Intl.NumberFormat('fr-FR', { maximumFractionDigits: 4 }).format(models['random-06'].predictions[4]);
    assert.ok((await status.textContent()).includes('RUL estimée ' + expected + ' cycles'));

    await csv.setInputFiles({ name: 'court.csv', mimeType: 'text/csv', buffer: Buffer.from(rows.slice(0, 30).join('\n')) });
    await page.click('#run');
    await waitForText('au moins 30 cycles');
    await csv.setInputFiles({ name: 'discontinu.csv', mimeType: 'text/csv',
      buffer: Buffer.from(rows.join('\n').replace(/\n15,/, '\n150,')) });
    await page.click('#run');
    await waitForText('discontinus');
    await csv.setInputFiles({ name: 'invalide.csv', mimeType: 'text/csv',
      buffer: Buffer.from(rows.join('\n').replace(/\n1,[^,]+,/, '\n1,NaN,')) });
    await page.click('#run');
    await waitForText('Valeur numérique invalide');

    assert.deepEqual(errors, []);
    assert.ok(requests.some(request => request.url.endsWith('ort-wasm-simd-threaded.wasm')));
    assert.ok(requests.every(request => request.method === 'GET' && request.url.startsWith(origin + '/demo/')));
    const web = { chromium_version: browser.version(), threads: 1, execution_provider: 'wasm', warmup: 15,
      repeats: 120, wasm_bytes: (await readFile('dist/vendor/ort-wasm-simd-threaded.wasm')).length,
      request_count: requests.length, ...evidence };
    await writeFile(process.env.RUL_WEB_REPORT ?? 'evidence/web.json', JSON.stringify(web, null, 2) + '\n');
  } finally {
    if (browser) await browser.close();
    server.close();
  }
});
