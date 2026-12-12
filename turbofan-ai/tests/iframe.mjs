import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { readFile, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { preview } from 'vite'

const root = new URL('../', import.meta.url)
const readJson = async (file) => JSON.parse(await readFile(new URL(file, root)))
const fixtures = await readJson('../deployment/evidence/fixtures.json')
const manifest = await readJson('dist/models/manifest.json')
const inventory = await readJson('evidence/build.json')
const publicPaths = new Set(inventory.files.map((entry) => '/lab/' + entry.name))
publicPaths.add('/lab/')
const child = await preview({
  root: fileURLToPath(root),
  configFile: false,
  base: '/lab/',
  preview: { host: '127.0.0.1', port: 0 },
})
const origin = (server) => 'http://127.0.0.1:' + server.address().port
const childOrigin = origin(child.httpServer)
const assetRequests = []
child.httpServer.prependListener('request', (req, res) => {
  const path = req.url
  res.once('finish', () => assetRequests.push({
    method: req.method, path, status: res.statusCode, type: res.getHeader('content-type'),
  }))
})
const parentRequests = []
const parent = createServer((req, res) => {
  parentRequests.push([req.method, req.url])
  if (req.url !== '/') return res.writeHead(404).end()
  res.setHeader('Content-Type', 'text/html; charset=utf-8')
  res.end('<!doctype html><title>Local embedding test</title><link rel="icon" href="data:,">' +
    '<iframe title="Turbofan AI" width="1100" height="800" sandbox="allow-scripts allow-same-origin" ' +
    'src="' + childOrigin + '/lab/#prediction"></iframe>')
})
let browser
try {
  await new Promise((resolve) => parent.listen(0, '127.0.0.1', resolve))
  browser = await chromium.launch({ channel: 'chrome' })
  const page = await browser.newPage()
  const foreignRequests = []
  page.context().on('request', (req) => {
    const url = new URL(req.url())
    if (/^https?:$/.test(url.protocol) && ![origin(parent), childOrigin].includes(url.origin))
      foreignRequests.push(req.url())
  })
  await page.goto(origin(parent))
  const frame = page.frameLocator('iframe')
  await frame.getByRole('heading', { name: 'RUL prediction', exact: true }).waitFor()
  const embedded = page.frames().find((item) => item.parentFrame())
  assert.equal(await embedded.evaluate(() => crossOriginIsolated), false)
  assert.notEqual(new URL(embedded.url()).origin, new URL(page.url()).origin)
  const sample = fixtures.cases[0]
  const csv = [['cycle', ...manifest.features], ...sample.rows.map((row, i) => [101 + i, ...row])]
    .map((row) => row.join(',')).join('\n')
  await frame.locator('input[type=file]').setInputFiles({
    name: 'iframe-synthetic.csv', mimeType: 'text/csv', buffer: Buffer.from(csv),
  })
  await frame.getByRole('option', { name: 'iframe-synthetic.csv' }).waitFor({ state: 'attached' })
  await frame.getByLabel('Run mode').selectOption('compare')
  await frame.getByRole('button', { name: 'Run inference' }).click()
  await frame.getByTestId('rul').waitFor()
  const names = { baseline: 'Baseline', 'grid-05': 'Grid 05', 'random-06': 'Random 06' }
  const predictions = []
  for (const [id, label] of Object.entries(names)) {
    const row = frame.getByRole('row').filter({ has: frame.getByRole('rowheader', { name: label, exact: true }) })
    const value = Number(await row.getByRole('cell').first().textContent())
    const torchDelta = Math.abs(value - fixtures.predictions[id].pytorch_cpu[0])
    const cpuDelta = Math.abs(value - fixtures.predictions[id].onnx_cpu[0])
    assert(Math.max(torchDelta, cpuDelta) <= fixtures.atol_cycles)
    predictions.push({ model: id, value, torchDelta, cpuDelta })
  }
  const wasm = assetRequests.find((entry) => entry.path.endsWith('.wasm'))
  assert.match(wasm?.type ?? '', /^application\/wasm\b/i)
  assert.equal(assetRequests.filter((entry) => entry.path.endsWith('.onnx')).length, 3)
  assert.deepEqual(assetRequests.filter((r) => r.method !== 'GET' || !publicPaths.has(r.path) || r.status !== 200), [])
  assert(parentRequests.every(([method, path]) => method === 'GET' && ['/', '/favicon.ico'].includes(path)))
  assert.deepEqual(foreignRequests, [])
  const result = {
    browser: 'Chrome ' + browser.version(), distinctLoopbackOrigins: true, crossOriginIsolated: false,
    sandbox: 'allow-scripts allow-same-origin', fixture: sample.id, wasmContentType: wasm.type,
    modelDownloads: 3, staticAssetRequests: assetRequests.length, externalRequests: 0,
    toleranceCycles: fixtures.atol_cycles, predictions,
  }
  await writeFile(new URL('evidence/iframe.json', root), JSON.stringify(result, null, 2) + '\n')
  console.log(JSON.stringify(result, null, 2))
} finally {
  await browser?.close()
  parent.closeAllConnections()
  await new Promise((resolve) => parent.close(resolve))
  await child.close()
}
