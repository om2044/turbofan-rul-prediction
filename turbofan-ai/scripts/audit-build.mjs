import assert from 'node:assert/strict'
import { readdir, readFile, writeFile, mkdir } from 'node:fs/promises'
import { createHash } from 'node:crypto'
const app = new URL('../', import.meta.url)
const dist = new URL('dist/', app)
const archive = new URL('../deployment/', app)
async function files(dir, prefix = '') {
  const contents = await readdir(dir, { withFileTypes: true })
  const names = await Promise.all(
    contents.map((e) =>
      e.isDirectory()
        ? files(new URL(e.name + '/', dir), prefix + e.name + '/')
        : [prefix + e.name],
    ),
  )
  return names.flat().sort()
}
const sha = (b) => createHash('sha256').update(b).digest('hex')
const manifest = JSON.parse(
  await readFile(new URL('assets/manifest.json', archive)),
)
const expected = new Set([
  'index.html',
  'inference.js',
  'models/manifest.json',
  ...Object.values(manifest.models).map((m) => 'models/' + m.file),
  ...[
    'ort.wasm.min.mjs',
    'ort-wasm-simd-threaded.mjs',
    'ort-wasm-simd-threaded.wasm',
  ].map((n) => 'vendor/' + n),
  ...[
    'Dependencies.txt',
    'Sahoo.txt',
    'ONNX-Runtime-LICENSE.txt',
    'ONNX-Runtime-ThirdPartyNotices.txt',
  ].map((n) => 'licenses/' + n),
])
const entries = []
for (const name of await files(dist)) {
  if (!expected.delete(name)) {
    const chunk =
      /^assets\/(index|About|Plot|Benchmark|Workbench|inference\.worker)-[\w-]+\.(js|css)$/
    const font =
      /^assets\/(barlow|ibm-plex-mono)-latin-(400|500|600|700)-normal-[\w-]+\.woff2$/
    assert(
      chunk.test(name) || font.test(name),
      'Unexpected public file: ' + name,
    )
  }
  const bytes = await readFile(new URL(name, dist))
  const digest = sha(bytes)
  const model = Object.values(manifest.models).find(
    (m) => name === 'models/' + m.file,
  )
  if (model) assert.equal(digest, model.sha256)
  if (name === 'inference.js')
    assert.equal(
      digest,
      sha(await readFile(new URL('probe/inference.js', archive))),
    )
  if (name === 'models/manifest.json')
    assert.equal(
      digest,
      sha(await readFile(new URL('assets/' + name.split('/').at(-1), archive))),
    )
  if (!/\.wasm$|\.onnx$|\.woff2?$/.test(name)) {
    const source = bytes.toString()
    assert(
      !/[A-Z]:[\\/]+Users[\\/]|\/Users\/[^/\s]+\/|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----|hf_[a-zA-Z0-9]{30,}|\bR\d{9}\b/i.test(
        source,
      ),
      'Private data pattern: ' + name,
    )
  }
  entries.push({ name, bytes: bytes.length, sha256: digest })
}
assert.equal(
  expected.size,
  0,
  'Required static assets missing: ' + [...expected],
)
await mkdir(new URL('evidence/', app), { recursive: true })
await writeFile(
  new URL('evidence/build.json', app),
  JSON.stringify(
    { bytes: entries.reduce((n, e) => n + e.bytes, 0), files: entries },
    null,
    2,
  ) + '\n',
)
console.log(
  'Verified',
  entries.length,
  'static files, three model hashes and the original inference module.',
)
