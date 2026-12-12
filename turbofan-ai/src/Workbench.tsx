import { useEffect, useRef, useState } from 'react'
import {
  Activity,
  ArrowRight,
  Clock3,
  Database,
  FileUp,
  FlaskConical,
  Layers3,
  Play,
  Upload,
} from 'lucide-react'
import {
  manifest,
  maxBytes,
  modelIds,
  modelNames,
  readCsv,
  sensors,
  synthetic,
  shortNames,
  windowAt,
  type Engine,
  type ModelId,
} from './data'
import { infer, type Sample } from './runtime'
import { Panel, Table, Title } from './UI'
import Plot from './Plot'
const demo = synthetic(1)
const demoCsv = 'data:text/csv;charset=utf-8,' + encodeURIComponent(
  [['cycle', ...sensors], ...demo.rows.map((row, i) => [demo.first + i, ...row])]
    .map((row) => row.join(','))
    .join('\n'),
)

type Props = {
  prediction: boolean
  engines: Engine[]
  engine: Engine
  cycle: number
  setCycle: (n: number) => void
  select: (e: Engine) => void
  add: (e: Engine[]) => void
  loadDemo: () => void
}
function Source({ engines, engine, cycle, setCycle, select, add, loadDemo }: Props) {
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const first = engine.first + 29,
    last = engine.first + engine.rows.length - 1
  async function upload(files: File[]) {
    if (!files.length) return
    setBusy(true)
    setError('')
    try {
      if (files.length + engines.length > 10)
        throw Error(
          'Up to 8 local engines can be loaded per session. Reload to clear them.',
        )
      const batch: Engine[] = []
      for (const file of files) {
        if (file.size > maxBytes) throw Error(file.name + ' exceeds 5 MiB.')
        try {
          const text = new TextDecoder('utf-8', { fatal: true }).decode(
            await file.arrayBuffer(),
          )
          batch.push({
            ...readCsv(text),
            id: crypto.randomUUID(),
            name: file.name,
            origin: 'Local CSV',
          })
        } catch (e) {
          throw Error(file.name + ' — ' + (e as Error).message)
        }
      }
      add(batch)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
      if (input.current) input.current.value = ''
    }
  }
  return (
    <Panel
      title="Trajectory source"
      note="One engine per CSV. Imported data stays on this device."
    >
      <div className="controls">
        <label>
          Engine
          <select
            aria-label="Engine"
            value={engine.id}
            onChange={(e) =>
              select(engines.find((x) => x.id === e.target.value)!)
            }
          >
            {engines.map((e) => (
              <option key={e.id} value={e.id}>
                {e.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Observation cycle{' '}
          <input
            aria-label="Observation cycle"
            type="number"
            key={engine.id + '-' + cycle}
            defaultValue={cycle}
            min={first}
            max={last}
            onBlur={(e) => {
              const n = e.target.valueAsNumber
              if (Number.isInteger(n) && n >= first && n <= last) {
                setCycle(n)
                setError('')
              } else {
                setError(
                  'Choose a whole cycle between ' +
                    first +
                    ' and ' +
                    last +
                    '.',
                )
                e.target.value = String(cycle)
              }
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur()
            }}
          />
        </label>
        <div className="upload">
          <button
            className="button secondary"
            disabled={busy}
            onClick={() => {
              setError('')
              loadDemo()
            }}
          >
            <FlaskConical size={15} /> Try demo data
          </button>
          <button
            disabled={busy}
            className="button secondary"
            onClick={() => input.current?.click()}
          >
            <Upload size={15} />
            {busy ? 'Reading…' : 'Import CSV'}
          </button>
          <input
            aria-label="Import engine CSV files"
            type="file"
            accept=".csv,text/csv"
            multiple
            ref={input}
            hidden
            onChange={(e) => void upload(Array.from(e.target.files || []))}
          />
        </div>
      </div>
      <div className="sliderline">
        <span>{first}</span>
        <input
          aria-label="Observation cycle slider"
          type="range"
          min={first}
          max={last}
          value={cycle}
          onChange={(e) => setCycle(Number(e.target.value))}
        />
        <span>{last}</span>
      </div>
      <details className="format">
        <summary>CSV format & sample file</summary>
        <p>
          UTF-8, comma-separated, finite decimal values. Include at least 30
          consecutive positive cycles, up to 25,000 rows and 5 MiB. Headers can
          appear in any order.
        </p>
        <code>{['cycle', ...sensors].join(',')}</code>
        <a download="synthetic-engine-01.csv" href={demoCsv}>
          Download synthetic sample CSV
        </a>
      </details>
      {error && (
        <p role="alert" className="alert">
          {error}
        </p>
      )}
    </Panel>
  )
}
function TrajectoryInfo({ engine, cycle }: { engine: Engine; cycle: number }) {
  return (
    <div className="strip">
      {[
        [Database, 'Data origin', engine.origin],
        [Activity, 'Trajectory', engine.rows.length + ' cycles'],
        [Layers3, 'Input window', cycle - 29 + '–' + cycle],
        [
          Clock3,
          'Cycle range',
          engine.first + '–' + (engine.first + engine.rows.length - 1),
        ],
      ].map(([I, title, value]) => {
        const Icon = I as typeof Clock3
        return (
          <div key={String(title)}>
            <Icon size={16} />
            <span>
              {String(title)}
              <b>{String(value)}</b>
            </span>
          </div>
        )
      })}
    </div>
  )
}
function Explorer({ engine, cycle }: { engine: Engine; cycle: number }) {
  const [selected, setSelected] = useState([sensors[0], sensors[1]]),
    [scale, setScale] = useState('standardized')
  const stride = Math.ceil(engine.rows.length / 500)
  const start = cycle - 29
  const points = engine.rows.flatMap((r, i) => {
    const c = engine.first + i
    if (
      i % stride &&
      c !== start &&
      c !== cycle &&
      i !== engine.rows.length - 1
    )
      return []
    return [
      Object.fromEntries([
        ['Cycle', c],
        ...selected.map((s) => {
          const j = sensors.indexOf(s)
          return [
            s,
            scale === 'raw'
              ? r[j]
              : (r[j] - manifest.scaler.mean[j]) / manifest.scaler.scale[j],
          ]
        }),
      ]),
    ]
  })
  return (
    <>
      <Panel
        title="Sensor telemetry"
        note={'Shaded input window · cycles ' + start + '–' + cycle}
        action={
          <select
            aria-label="Display scale"
            value={scale}
            onChange={(e) => setScale(e.target.value)}
          >
            <option value="standardized">Standardized</option>
            <option value="raw">Raw values</option>
          </select>
        }
      >
        <div className="sensor-list" aria-label="Sensor channels">
          {sensors.map((s) => (
            <button
              aria-pressed={selected.includes(s)}
              key={s}
              disabled={selected.length === 1 && selected[0] === s}
              onClick={() =>
                setSelected((prev) =>
                  prev.includes(s) ? prev.filter((t) => t !== s) : [...prev, s],
                )
              }
            >
              {s.toUpperCase()}
            </button>
          ))}
        </div>
        <Plot
          data={points}
          x="Cycle"
          series={selected}
          band={[start, cycle]}
          unit={
            scale === 'raw'
              ? 'Raw sensor values'
              : 'Standard deviations from training mean'
          }
        />
        {stride > 1 && (
          <p className="panel-foot">
            Chart sampled every {stride} cycles. Inference uses all 30
            observations.
          </p>
        )}
      </Panel>
      <Panel
        title="Observation detail"
        note={'Raw sensor readings at cycle ' + cycle}
      >
        <div className="readings">
          {sensors.map((s, i) => (
            <div key={s}>
              <span>{s.toUpperCase()}</span>
              <b>
                {Number(engine.rows[cycle - engine.first][i].toPrecision(7))}
              </b>
            </div>
          ))}
        </div>
      </Panel>
    </>
  )
}
function Prediction({ engine, cycle }: { engine: Engine; cycle: number }) {
  const [model, setModel] = useState<ModelId>('grid-05'),
    [mode, setMode] = useState('single')
  const [result, setResult] = useState<Sample[]>([]),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false)
  const latest = useRef(0)
  useEffect(
    () => () => {
      latest.current++
    },
    [],
  )
  function clear() {
    latest.current++
    setResult([])
    setError('')
    setBusy(false)
  }
  async function run() {
    const id = ++latest.current
    setResult([])
    setError('')
    setBusy(true)
    try {
      const end = cycle - engine.first + 1
      const rows =
        mode === 'history'
          ? engine.rows.slice(Math.max(0, end - 149), end)
          : windowAt(engine, cycle)
      const samples = await infer({
        models: mode === 'compare' ? [...modelIds] : [model],
        rows,
        first: cycle - rows.length + 1,
        history: mode === 'history',
      })
      if (latest.current === id) setResult(samples)
    } catch (e) {
      if (latest.current === id) setError((e as Error).message)
    } finally {
      if (latest.current === id) setBusy(false)
    }
  }
  const last =
    mode === 'compare' ? result.find((r) => r.model === model) : result.at(-1)
  return (
    <>
      <Panel title="Inference console" note="ONNX Runtime Web · WASM · seed 34">
        <div className="controls">
          <label>
            Model
            <select
              aria-label="Model"
              value={model}
              onChange={(e) => {
                clear()
                setModel(e.target.value as ModelId)
              }}
            >
              {modelIds.map((id) => (
                <option value={id} key={id}>
                  {modelNames[id]}
                </option>
              ))}
            </select>
          </label>
          <label>
            Run mode
            <select
              aria-label="Run mode"
              value={mode}
              onChange={(e) => {
                clear()
                setMode(e.target.value)
              }}
            >
              <option value="single">Selected model</option>
              <option value="compare">Compare all models</option>
              <option value="history">Successive predictions</option>
            </select>
          </label>
          <button className="button primary" disabled={busy} onClick={run}>
            <Play size={15} />
            {busy ? 'Running…' : 'Run inference'}
          </button>
        </div>
        {mode === 'history' && (
          <p className="note">
            One prediction per cycle for up to 120 consecutive windows ending at
            cycle {cycle}.
          </p>
        )}
        {error && (
          <p role="alert" className="alert">
            {error}
          </p>
        )}
      </Panel>
      <Panel
        title="Prediction output"
        note={
          last
            ? engine.name + ' · ' + engine.origin + ' · cycle ' + cycle
            : 'Results appear after a local inference run.'
        }
      >
        {last ? (
          <>
            <div className="output" aria-live="polite">
              <div>
                <span>Estimated remaining life</span>
                <strong data-testid="rul">
                  {last.rul.toFixed(3)} <small>cycles</small>
                </strong>
              </div>
              <div>
                <span>{modelNames[last.model]}</span>
                <b>{last.ms.toFixed(2)} ms</b>
                <small>Measured model call</small>
              </div>
            </div>
            {result.some((r) => r.rul < 0 || r.rul > 125) && (
              <p role="alert" className="alert">
                A raw prediction is outside the 0–125 cycle training target
                range. Values are shown without clipping.
              </p>
            )}
            {mode === 'compare' && (
              <Table
                heads={['Model', 'Raw RUL (cycles)', 'Inference (ms)']}
                rows={result.map((r) => [
                  shortNames[r.model],
                  r.rul,
                  r.ms.toFixed(3),
                ])}
              />
            )}
            {mode === 'history' && (
              <Plot
                data={result.map((r) => ({ Cycle: r.cycle, RUL: r.rul }))}
                x="Cycle"
                series={['RUL']}
                unit="Predicted cycles remaining"
              />
            )}
          </>
        ) : (
          <div className="empty">
            <FlaskConical size={25} />
            <p>
              {busy
                ? 'Loading the model and computing locally…'
                : 'Ready for inference'}
            </p>
            <small>
              {engine.origin} trajectory · window {cycle - 29}–{cycle}
            </small>
          </div>
        )}
      </Panel>
    </>
  )
}
export default function Workbench(props: Props) {
  const { engine, cycle, prediction } = props
  return (
    <>
      <Title
        tag="Analysis workspace"
        title={prediction ? 'RUL prediction' : 'Engine explorer'}
      >
        {prediction
          ? 'Estimate remaining useful life from an observed sensor window.'
          : 'Inspect sensor trajectories and choose the window used for inference.'}
      </Title>
      <Source {...props} />
      <TrajectoryInfo engine={engine} cycle={cycle} />
      {prediction ? (
        <Prediction
          key={engine.id + '/' + cycle}
          engine={engine}
          cycle={cycle}
        />
      ) : (
        <Explorer engine={engine} cycle={cycle} />
      )}
      {!prediction && (
        <a className="button secondary" href="#prediction">
          Predict at cycle {cycle}
          <ArrowRight size={15} />
        </a>
      )}
      {engine.origin === 'Synthetic' && (
        <p className="source-note">
          <FileUp size={15} />
          This reproducible synthetic example has no measured failure time or
          ground-truth RUL.
        </p>
      )}
    </>
  )
}
