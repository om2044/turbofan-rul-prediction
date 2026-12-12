import manifest from '../../deployment/assets/manifest.json' with { type: 'json' }
export { manifest }
export const sensors = manifest.features
export const modelIds = ['baseline', 'grid-05', 'random-06'] as const
export type ModelId = (typeof modelIds)[number]
export const modelNames: Record<ModelId, string> = {
  baseline: 'Baseline LSTM',
  'grid-05': 'Grid Search LSTM',
  'random-06': 'Random Search LSTM',
}
export const shortNames: Record<string, string> = {
  baseline: 'Baseline',
  'grid-05': 'Grid 05',
  'random-06': 'Random 06',
}
export type Engine = {
  id: string
  name: string
  origin: 'Synthetic' | 'Local CSV'
  first: number
  rows: number[][]
}
export const maxBytes = 5 * 1024 * 1024
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i
export function readCsv(source: string): Pick<Engine, 'first' | 'rows'> {
  const lines = source
    .replace(/^\uFEFF/, '')
    .trim()
    .split(/\r?\n/)
  const header = lines
    .shift()!
    .split(',')
    .map((c) => c.trim())
  const names = ['cycle', ...sensors]
  const positions = names.map((n) => header.indexOf(n))
  if (header.length !== names.length || positions.includes(-1))
    throw Error('Expected exactly these columns: ' + names.join(', ') + '.')
  if (lines.length < manifest.window)
    throw Error('At least 30 consecutive cycles are required.')
  if (lines.length > 25000)
    throw Error('This workspace supports up to 25,000 cycles per engine.')
  let first = 0
  const rows = lines.map((line, i) => {
    const cells = line.split(',').map((c) => c.trim())
    if (cells.length !== names.length)
      throw Error('Wrong column count on line ' + (i + 2) + '.')
    const values = positions.map((p, j) => {
      const v = Number(cells[p])
      if (!decimal.test(cells[p]) || !Number.isFinite(v))
        throw Error(
          'Missing or invalid number for ' +
            names[j] +
            ' on line ' +
            (i + 2) +
            '.',
        )
      return v
    })
    const cycle = values.shift()!
    if (i === 0) first = cycle
    if (!Number.isSafeInteger(cycle) || cycle < 1 || cycle !== first + i)
      throw Error(
        'Expected consecutive positive cycles on line ' + (i + 2) + '.',
      )
    return values
  })
  return { first, rows }
}
export function synthetic(variant: number): Engine {
  const length = variant === 1 ? 150 : 105
  const rows = Array.from({ length }, (_, i) =>
    sensors.map((_, j) => {
      const t = i / (length - 1)
      const z =
        (j % 3 === 0 ? -1 : 1) * (2.5 * t * t - 0.85) +
        0.28 * Math.sin(i * 0.2 + j * 0.62 + variant) +
        0.11 * Math.cos(i * 0.67 + j + variant * t * 4)
      return manifest.scaler.mean[j] + manifest.scaler.scale[j] * z
    }),
  )
  return {
    id: 'demo-' + variant,
    name: 'Synthetic engine ' + String(variant).padStart(2, '0'),
    origin: 'Synthetic',
    first: 1,
    rows,
  }
}
export function windowAt(engine: Engine, cycle: number) {
  const end = cycle - engine.first + 1
  if (!Number.isInteger(end) || end < 30 || end > engine.rows.length)
    throw Error('Select a cycle with 30 observations.')
  return engine.rows.slice(end - 30, end)
}
