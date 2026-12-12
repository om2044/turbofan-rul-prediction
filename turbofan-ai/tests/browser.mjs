import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { readFile, writeFile, mkdir, stat } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium, firefox, webkit } from 'playwright-core'
const app = fileURLToPath(new URL('../', import.meta.url))
const dist = path.join(app, 'dist'),
  evidence = path.join(app, 'evidence')
const fixtures = JSON.parse(
  await readFile(path.join(app, '../deployment/evidence/fixtures.json')),
)
const manifest = JSON.parse(
  await readFile(path.join(dist, 'models/manifest.json')),
)
await mkdir(evidence, { recursive: true })
let requests = [],
  breakModel = false
const mime = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.css': 'text/css',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.woff2': 'font/woff2',
  '.csv': 'text/csv',
}
const server = createServer(async (req, res) => {
  const pathname = new URL(req.url, 'http://localhost').pathname
  requests.push({ method: req.method, path: pathname })
  const f = path.resolve(dist, '.' + pathname.replace(/^\/lab\//, '/'))
  if (
    !pathname.startsWith('/lab/') ||
    !(f === dist || f.startsWith(dist + path.sep)) ||
    (breakModel && pathname.endsWith('.onnx'))
  ) {
    res.writeHead(404)
    res.end()
    return
  }
  try {
    const file = (await stat(f)).isDirectory() ? path.join(f, 'index.html') : f
    const b = await readFile(file)
    res.writeHead(200, {
      'Content-Type': mime[path.extname(file)] || 'application/octet-stream',
    })
    res.end(b)
  } catch {
    res.writeHead(404)
    res.end()
  }
})
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
const base = 'http://127.0.0.1:' + server.address().port + '/lab/'
const targets = {
  chrome: [chromium, { channel: 'chrome' }],
  edge: [chromium, { channel: 'msedge' }],
  firefox: [firefox, {}],
  webkit: [webkit, {}],
}
const pages = {
  overview: 'Lab overview',
  explorer: 'Engine explorer',
  prediction: 'RUL prediction',
  benchmark: 'Model benchmark',
  about: 'About the lab',
}
const ids = Object.keys(manifest.models)
const csv = (rows, first = 1) =>
  [['cycle', ...manifest.features], ...rows.map((r, i) => [i + first, ...r])]
    .map((r) => r.join(','))
    .join('\n')
async function check(target) {
  const [engine, options] = targets[target]
  const browser = await engine.launch({ headless: true, ...options })
  try {
    const ctx = await browser.newContext({
      viewport: { width: 1440, height: 1000 },
      reducedMotion: 'reduce',
    })
    const errors = [],
      external = [],
      scores = []
    const page = await ctx.newPage()
    ctx.on('request', (r) => {
      if (
        !r.url().startsWith(base) &&
        !r.url().startsWith('blob:') &&
        !r.url().startsWith('data:')
      )
        external.push(r.url())
    })
    page.on('pageerror', (e) => errors.push(e.message))
    page.setDefaultTimeout(12000)
    requests = []
    await page.goto(base)
    await page
      .getByRole('heading', { name: pages.overview, exact: true })
      .waitFor()
    assert(!requests.some((r) => /\.onnx$|\.wasm$/.test(r.path)))
    async function waitLayout() {
      await page.evaluate(() => document.fonts.ready)
      await page.waitForTimeout(160)
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
        'page overflows viewport',
      )
    }
    async function visit(id) {
      await page.goto(base + '#' + id)
      await page
        .getByRole('heading', { name: pages[id], exact: true })
        .waitFor()
    }
    async function shot(id) {
      await waitLayout()
      if (target === 'chrome')
        await page.screenshot({
          path: path.join(evidence, id + '.png'),
          fullPage: true,
          animations: 'disabled',
        })
    }
    let terminalEstimate
    for (const id of Object.keys(pages)) {
      if (id !== 'overview')
        await page.locator('nav a[href="#' + id + '"]').click()
      await page
        .getByRole('heading', { name: pages[id], exact: true })
        .waitFor()
      if (id === 'explorer') {
        await page.getByRole('button', { name: 'S7', exact: true }).click()
        assert.equal(
          await page
            .getByRole('button', { name: 'S7', exact: true })
            .getAttribute('aria-pressed'),
          'true',
        )
        await page.getByLabel('Engine', { exact: true }).selectOption('demo-2')
        await page.getByRole('spinbutton').fill('82')
        await page.getByRole('spinbutton').press('Enter')
        await page.getByText('Shaded input window · cycles 53–82').waitFor()
      }
      if (id === 'prediction') {
        await page.getByLabel('Run mode').selectOption('compare')
        await page.getByRole('button', { name: 'Run inference' }).click()
        await page.getByTestId('rul').waitFor()
        assert.equal(await page.locator('tbody tr').count(), 3)
        terminalEstimate = await page.getByTestId('rul').textContent()
      }
      if (id === 'benchmark') {
        for (const tab of [
          'Cross-validation',
          'Search trials',
          'Learning curves',
          'Official test',
        ]) {
          await page.getByRole('button', { name: tab, exact: true }).click()
          if (tab === 'Learning curves') await shot('learning-curves')
        }
      }
      await shot(id)
    }
    const modelRequests = requests.filter((r) =>
      r.path.endsWith('.onnx'),
    ).length
    await visit('prediction')
    await page.getByLabel('Run mode').selectOption('history')
    await page.getByRole('button', { name: 'Run inference' }).click()
    await page.getByTestId('rul').waitFor()
    await page.locator('.recharts-line').waitFor()
    assert.equal(await page.getByTestId('rul').textContent(), terminalEstimate)
    await shot('prediction-history')
    assert.equal(
      requests.filter((r) => r.path.endsWith('.onnx')).length,
      modelRequests,
      'cached sessions',
    )
    await page.getByRole('spinbutton').fill('81')
    await page.getByRole('spinbutton').press('Enter')
    assert.equal(await page.getByTestId('rul').count(), 0)
    await page
      .locator('input[type=file]')
      .setInputFiles({
        name: 'invalid.csv',
        mimeType: 'text/csv',
        buffer: Buffer.from('cycle,s2\n1,no'),
      })
    await page
      .getByRole('alert')
      .filter({ hasText: 'Expected exactly' })
      .waitFor()
    await page
      .locator('input[type=file]')
      .setInputFiles({
        name: 'oversize.csv',
        mimeType: 'text/csv',
        buffer: Buffer.alloc(5242881, 48),
      })
    await page.getByRole('alert').filter({ hasText: '5 MiB' }).waitFor()
    for (let i = 0; i < fixtures.cases.length; i++) {
      if (i % 8 === 0) {
        await page.reload()
        await page.getByLabel('Run mode').waitFor()
      }
      const source = csv(fixtures.cases[i].rows, 101)
      await page
        .locator('input[type=file]')
        .setInputFiles({
          name: 'fixture-' + i + '.csv',
          mimeType: 'text/csv',
          buffer: Buffer.from(source),
        })
      await page
        .getByRole('option', { name: 'fixture-' + i + '.csv', exact: true })
        .waitFor({ state: 'attached' })
      await page.getByLabel('Run mode').selectOption('compare')
      await page.getByRole('button', { name: 'Run inference' }).click()
      await page.getByTestId('rul').waitFor()
      const rows = await page.locator('tbody tr').allTextContents()
      assert.equal(rows.length, 3)
      for (const [j, id] of ids.entries()) {
        const value = Number(
          await page
            .locator('tbody tr')
            .nth(j)
            .locator('td')
            .first()
            .textContent(),
        )
        const errors = Object.fromEntries(
          ['pytorch_cpu', 'onnx_cpu'].map((k) => [
            k,
            Math.abs(fixtures.predictions[id][k][i] - value),
          ]),
        )
        assert(
          Object.values(errors).every((e) => e <= fixtures.atol_cycles),
          'fixture mismatch ' + id + '/' + i,
        )
        scores.push({ fixture: i, model: id, value, ...errors })
      }
      if (scores.slice(-3).some((s) => s.value > 125 || s.value < 0))
        await page
          .getByRole('alert')
          .filter({ hasText: 'without clipping' })
          .waitFor()
    }
    await page.reload()
    await page.getByRole('heading', { name: pages.prediction, exact: true }).waitFor()
    await visit('overview')
    for (const width of [390, 768]) {
      await page.setViewportSize({ width, height: 844 })
      for (const id of Object.keys(pages)) {
        await page.getByRole('button', { name: 'Open menu' }).click()
        await page.locator('nav a[href="#' + id + '"]').click()
        await page
          .getByRole('heading', { name: pages[id], exact: true })
          .waitFor()
        await waitLayout()
        if (id === 'prediction') {
          await page.getByRole('button', { name: 'Run inference' }).click()
          await page.getByTestId('rul').waitFor()
          await waitLayout()
        }
        if (width === 390 && target === 'chrome')
          await page.screenshot({
            path: path.join(evidence, id + '-mobile.png'),
            fullPage: true,
          })
      }
    }
    let capacity
    if (target === 'chrome') {
      await page.reload()
      await visit('explorer')
      const devtools = await ctx.newCDPSession(page)
      async function retainedHeap() {
        await devtools.send('HeapProfiler.collectGarbage')
        return (await devtools.send('Runtime.getHeapUsage')).usedSize
      }
      const before = await retainedHeap()
      const rows = Array(25000).fill(manifest.scaler.mean.map((v) => +v.toFixed(2)))
      const buffer = Buffer.from(csv(rows))
      assert(buffer.length <= 5 * 1024 * 1024)
      const batch = Array.from({ length: 8 }, (_, i) => ({
        name: 'synthetic-load-' + i + '.csv', mimeType: 'text/csv', buffer,
      }))
      await page.locator('input[type=file]').setInputFiles(batch)
      await page.getByRole('option', { name: batch[7].name }).waitFor({ state: 'attached', timeout: 30000 })
      await page.getByText('25000 cycles', { exact: true }).waitFor()
      await waitLayout()
      const after = await retainedHeap()
      await page.locator('input[type=file]').setInputFiles(batch[0])
      await page.getByRole('alert').filter({ hasText: '8 local engines' }).waitFor()
      capacity = { engines: 8, cyclesPerEngine: 25000, bytesPerFile: buffer.length, retainedPageHeapDeltaBytes: after - before }
      await devtools.detach()
    }
    breakModel = true
    await page.reload()
    await visit('prediction')
    await page.getByRole('button', { name: 'Run inference' }).click()
    await page
      .getByRole('alert')
      .filter({ hasText: 'Inference failed' })
      .waitFor()
    assert.equal(await page.getByTestId('rul').count(), 0)
    breakModel = false
    await page.addInitScript(() =>
      Object.defineProperty(window, 'Worker', { value: undefined }),
    )
    await page.reload()
    await page.getByRole('button', { name: 'Run inference' }).click()
    await page
      .getByRole('alert')
      .filter({ hasText: 'needs Web Workers' })
      .waitFor()
    assert.equal(errors.length, 0, errors.join('\n'))
    assert.equal(external.length, 0, external.join('\n'))
    assert(requests.every((r) => r.method === 'GET'))
    assert(requests.some((r) => r.path.endsWith('.wasm')))
    const report = {
      target,
      version: browser.version(),
      parityCases: scores.length,
      maxTorch: Math.max(...scores.map((s) => s.pytorch_cpu)),
      maxCpu: Math.max(...scores.map((s) => s.onnx_cpu)),
      atol: fixtures.atol_cycles,
      viewports: [1440, 768, 390],
      pages: Object.keys(pages),
      externalRequests: external.length,
      nonGetRequests: 0,
      errors,
      capacity,
      modelFailureHandled: true,
      unavailableWorkerHandled: true,
      scores,
    }
    await writeFile(
      path.join(evidence, target + '.json'),
      JSON.stringify(report, null, 2) + '\n',
    )
    console.log(
      target,
      report.version,
      scores.length,
      'predictions; max difference',
      report.maxTorch,
      report.maxCpu,
    )
  } finally {
    breakModel = false
    await browser.close()
  }
}
try {
  for (const target of process.argv.slice(2).length
    ? process.argv.slice(2)
    : Object.keys(targets))
    await check(target)
} finally {
  server.closeAllConnections()
  await new Promise((resolve) => server.close(resolve))
}
