import {
  Activity,
  ArrowRight,
  Box,
  ChartNoAxesCombined,
  Cpu,
  Focus,
  Layers3,
  ScanLine,
  Waypoints,
} from 'lucide-react'
import Turbine from './Turbine'
import { More, Panel, Title } from './UI'
const kpis = [
  { label: 'Test engines', value: '100', unit: 'engines', Icon: Focus },
  { label: 'Selected sensors', value: '14', unit: 'channels', Icon: Activity },
  { label: 'Input window', value: '30', unit: 'cycles', Icon: Layers3 },
  {
    label: 'Trainable parameters',
    value: '150,753',
    unit: 'weights & biases',
    Icon: Cpu,
  },
]
export default function Overview({ loadDemo }: { loadDemo: () => void }) {
  return (
    <>
      <Title tag="Workspace" title="Lab overview" />
      <section className="hero">
        <div className="hero-copy">
          <span className="hero-tag">
            <i /> NASA C-MAPSS / FD001
          </span>
          <h2>
            Predicting engine
            <br />
            <em>remaining life.</em>
          </h2>
          <p>
            Explore turbofan sensor trajectories and estimate remaining useful
            life with an LSTM running in your browser.
          </p>
          <div className="hero-actions">
            <button className="button primary" onClick={loadDemo}>
              Try demo data <ArrowRight size={16} />
            </button>
            <a className="button secondary" href="#prediction">
              Open prediction lab
            </a>
          </div>
        </div>
        <figure className="blueprint">
          <Turbine />
          <figcaption>
            <span>FIG. 01</span> TURBOFAN ASSEMBLY <span> / SCHEMATIC</span>
          </figcaption>
        </figure>
      </section>
      <div className="kpis">
        {kpis.map(({ Icon, ...k }) => (
          <div className="kpi" key={k.label}>
            <div>
              <span>{k.label}</span>
              <Icon size={17} />
            </div>
            <strong>{k.value}</strong>
            <small>{k.unit}</small>
          </div>
        ))}
      </div>
      <div className="grid-two">
        <Panel
          title="Model performance"
          note="Official test · mean RMSE across three seeds"
          action={<More to="benchmark">Benchmark</More>}
        >
          <div className="bars">
            {[
              ['Baseline', '15.07'],
              ['Grid 05', '14.63'],
              ['Random 06', '15.43'],
            ].map(([name, value], i) => (
              <div className="barrow" key={name}>
                <span>{name}</span>
                <div className="bartrack">
                  <i
                    style={{
                      width: (Number(value) / 18) * 100 + '%',
                      background: i === 1 ? '#64d8d8' : '#678098',
                    }}
                  />
                </div>
                <b>{value}</b>
              </div>
            ))}
          </div>
          <p className="panel-foot">
            <ChartNoAxesCombined size={16} />
            Grid 05 reduced RMSE by 2.89%. The 95% interval includes zero.
          </p>
        </Panel>
        <Panel
          title="Inference pipeline"
          note="From measurements to a cycle estimate"
          action={<More to="explorer">Explore</More>}
        >
          <ol className="pipeline">
            {[
              [
                ScanLine,
                'Sensor window',
                '30 consecutive cycles × 14 channels',
              ],
              [
                Waypoints,
                'Standardize & encode',
                'Training-set scaler → LSTM 128 / 64 / 32',
              ],
              [Box, 'Estimate RUL', 'Dense head → signed output in cycles'],
            ].map(([I, title, detail]) => {
              const Icon = I as typeof Box
              return (
                <li key={String(title)}>
                  <span>
                    <Icon size={17} />
                  </span>
                  <div>
                    <b>{String(title)}</b>
                    <small>{String(detail)}</small>
                  </div>
                </li>
              )
            })}
          </ol>
        </Panel>
      </div>
      <div className="research-note">
        <strong>Research protocol</strong>
        <p>
          FD001 simulates one operating condition and one fault mode.
          Engine-level cross-validation and equal-budget searches preceded the
          official test. Each 602 KiB ONNX export uses seed 34, selected
          independently of test performance. The reported gain remains
          statistically uncertain.
        </p>
      </div>
    </>
  )
}
