import type { ModelId } from './data'
import type { RuntimeRequest, RuntimeResponse, Sample } from './runtime'
import type { manifest } from './data'
type Manifest = typeof manifest
type Core = {
  loadManifest: () => Promise<Manifest>
  standardize: (rows: number[][], m: Manifest) => Float32Array
  openModel: (m: Manifest, id: ModelId) => Promise<object>
  predict: (
    session: object,
    m: Manifest,
    input: Float32Array,
  ) => Promise<number>
}
let core: Core | undefined
let config: Manifest | undefined
const sessions = new Map<ModelId, object>()
async function run(request: RuntimeRequest): Promise<Sample[]> {
  core ??= (await import(
    /* @vite-ignore */ new URL('inference.js', request.base).href
  )) as Core
  config ??= await core.loadManifest()
  const results: Sample[] = []
  for (const model of request.models) {
    if (!sessions.has(model))
      sessions.set(model, await core.openModel(config, model))
    for (
      let end = request.history ? 30 : request.rows.length;
      end <= request.rows.length;
      end++
    ) {
      const tensor = core.standardize(request.rows.slice(end - 30, end), config)
      const start = performance.now()
      const rul = await core.predict(sessions.get(model)!, config, tensor)
      results.push({
        model,
        cycle: request.first + end - 1,
        rul,
        ms: performance.now() - start,
      })
    }
  }
  return results
}
let queue = Promise.resolve()
self.onmessage = ({ data }: { data: RuntimeRequest }) => {
  queue = queue.then(async () => {
    let response: RuntimeResponse
    try {
      response = { id: data.id, samples: await run(data) }
    } catch {
      response = {
        id: data.id,
        error:
          'Inference failed. Check that the model and WebAssembly files are available, the browser supports WASM SIMD, and the sensor values fit float32. Retry after correcting the issue.',
      }
    }
    self.postMessage(response)
  })
}
