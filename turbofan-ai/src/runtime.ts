import type { ModelId } from './data'
export type Sample = { cycle: number; model: ModelId; rul: number; ms: number }
export type Job = {
  models: ModelId[]
  rows: number[][]
  first: number
  history: boolean
}
export type RuntimeRequest = Job & { base: string; id: number }
export type RuntimeResponse = { id: number; samples?: Sample[]; error?: string }
let worker: Worker | undefined
let next = 0
const pending = new Map<
  number,
  { resolve: (s: Sample[]) => void; reject: (e: Error) => void }
>()
function reset(reason: string) {
  worker?.terminate()
  worker = undefined
  for (const request of pending.values()) request.reject(new Error(reason))
  pending.clear()
}
export function infer(job: Job): Promise<Sample[]> {
  if (typeof Worker === 'undefined' || typeof WebAssembly === 'undefined')
    throw Error(
      'This browser needs Web Workers and WebAssembly. Try a supported browser.',
    )
  if (!worker) {
    worker = new Worker(new URL('./inference.worker.ts', import.meta.url), {
      type: 'module',
    })
    worker.onerror = () =>
      reset(
        'The inference worker failed to load. Check WebAssembly support and reload the page.',
      )
    worker.onmessageerror = () =>
      reset('The browser could not read the inference result.')
    worker.onmessage = ({ data }: { data: RuntimeResponse }) => {
      const task = pending.get(data.id)
      if (!task) return
      pending.delete(data.id)
      if (data.samples) task.resolve(data.samples)
      else task.reject(new Error(data.error || 'Inference failed.'))
    }
  }
  const id = ++next
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject })
    const base = new URL('./', document.baseURI).href
    try {
      worker!.postMessage({ ...job, base, id } satisfies RuntimeRequest)
    } catch (error) {
      pending.delete(id)
      reject(error)
    }
  })
}
