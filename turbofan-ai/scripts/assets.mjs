import { mkdir, copyFile, readFile, writeFile, readdir } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const app = fileURLToPath(new URL('../', import.meta.url))
const academic = path.resolve(app, '../deployment')
const pub = path.join(app, 'public')
const modules = path.join(app, 'node_modules')
const put = async (source, target) => {
  const out = path.join(pub, target)
  await mkdir(path.dirname(out), { recursive: true })
  await copyFile(source, out)
}
const manifest = JSON.parse(
  await readFile(path.join(academic, 'assets/manifest.json')),
)
for (const { file, bytes, sha256 } of Object.values(manifest.models)) {
  const source = path.join(academic, 'assets', file)
  const data = await readFile(source)
  if (
    data.length !== bytes ||
    createHash('sha256').update(data).digest('hex') !== sha256
  )
    throw Error('Model integrity check failed')
  await put(source, 'models/' + file)
}
await put(path.join(academic, 'assets/manifest.json'), 'models/manifest.json')
await put(path.join(academic, 'probe/inference.js'), 'inference.js')
for (const file of [
  'ort.wasm.min.mjs',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
])
  await put(path.join(modules, 'onnxruntime-web/dist', file), 'vendor/' + file)
for (const file of [
  'ONNX-Runtime-LICENSE.txt',
  'ONNX-Runtime-ThirdPartyNotices.txt',
])
  await put(path.join(academic, file), 'licenses/' + file)
await put(
  path.join(app, '../external/rul_codes_open/LICENSE.md'),
  'licenses/Sahoo.txt',
)
const lock = JSON.parse(await readFile(path.join(app, 'package-lock.json')))
const notices = []
for (const [folder, metadata] of Object.entries(lock.packages)) {
  if (!folder || metadata.dev || metadata.optional) continue
  const pkg = path.join(app, folder)
  const files = (await readdir(pkg)).filter((n) =>
    /^(licen[cs]e|copying|ofl|notice)([.-]|$)/i.test(n),
  )
  for (const name of files) {
    const content = await readFile(path.join(pkg, name), 'utf8')
    notices.push(
      folder.split('node_modules/').pop() +
        ' ' +
        metadata.version +
        '\n' +
        content,
    )
  }
}
await writeFile(
  path.join(pub, 'licenses/Dependencies.txt'),
  notices.join('\n\n'),
)
