import { useState } from 'react'
import { Database, GitPullRequest, Target } from 'lucide-react'
import archive from './benchmarks.json'
import { modelIds, shortNames } from './data'
import { Panel, Table, Title } from './UI'
import Plot from './Plot'
const f = (n: number, d = 2) => n.toFixed(d)
const modes = [
  'Official test',
  'Cross-validation',
  'Search trials',
  'Learning curves',
] as const
function Interval() {
  const r = archive.interval
  const pos = (n: number) => ((n + 1.5) / 2) * 100 + '%'
  return (
    <Panel
      title="Is the improvement conclusive?"
      note="Paired bootstrap · Grid 05 minus baseline RMSE"
    >
      <div className="ci">
        <div className="ci-line" />
        <div className="ci-zero" style={{ left: pos(0) }} />
        <div
          className="ci-band"
          style={{
            left: pos(r.percentile_ci95_low),
            width:
              ((r.percentile_ci95_high - r.percentile_ci95_low) / 2) * 100 +
              '%',
          }}
        />
        <i className="ci-point" style={{ left: pos(r.observed_delta) }} />
        <div className="ci-axis">
          {[-1.5, -1, -0.5, 0, 0.5].map((n) => (
            <span key={n} style={{ left: pos(n) }}>
              {n > 0 ? '+' : ''}
              {n}
            </span>
          ))}
        </div>
      </div>
      <div className="ci-values">
        <strong>−0.44 cycles observed</strong>
        <span>95% CI [−1.17, +0.25]</span>
      </div>
      <p className="panel-foot">
        Zero lies inside the interval. The observed 2.89% reduction is
        statistically uncertain across these 100 engines (
        {r.draws.toLocaleString('en-US')} paired draws).
      </p>
    </Panel>
  )
}
export default function Benchmark() {
  const [tab, setTab] = useState<(typeof modes)[number]>('Official test'),
    [seed, setSeed] = useState(34)
  const learning = Array.from({ length: 10 }, (_, i) =>
    Object.fromEntries([
      ['Epoch', i + 1],
      ...archive.learning
        .filter((r) => r.seed === seed && r.epoch === i + 1)
        .map((r) => [shortNames[r.model], r.train_mse]),
    ]),
  )
  return (
    <>
      <Title tag="Research archive" title="Model benchmark">
        Revisit the frozen experiments from development folds through the
        official FD001 test.
      </Title>
      <div className="bench-stats">
        {[
          [Database, '100', 'official test engines'],
          [GitPullRequest, '3', 'training seeds'],
          [Target, '14.63', 'best mean RMSE · cycles'],
        ].map(([I, n, label]) => {
          const Icon = I as typeof Database
          return (
            <div key={String(n)}>
              <Icon size={20} />
              <strong>{String(n)}</strong>
              <span>{String(label)}</span>
            </div>
          )
        })}
      </div>
      <div className="tabs" aria-label="Benchmark views">
        {modes.map((t) => (
          <button
            aria-pressed={t === tab}
            className={t === tab ? 'selected' : ''}
            key={t}
            onClick={() => setTab(t)}
          >
            {t}
          </button>
        ))}
      </div>
      {tab === 'Official test' ? (
        <>
          <Panel
            title="Official test results"
            note="Last window · mean of three seed-level scores on the same 100 engines"
          >
            <Table
              heads={[
                'Model',
                'RMSE ± SD (cycles)',
                'MAE (cycles)',
                'R²',
                'Training (s/seed)',
              ]}
              rows={archive.official.map((r) => [
                shortNames[r.model],
                f(r.rmse_mean) + ' ± ' + f(r.rmse_std),
                f(r.mae_mean),
                f(r.r2_mean, 3),
                f(r.train_seconds_mean),
              ])}
            />
          </Panel>
          <Interval />
          <Panel
            title="Results by seed"
            note="Seed 34 is the exported instance for each model. Seeds 83 and 137 complete the scientific comparison."
          >
            <Table
              heads={['Model', 'Seed', 'RMSE', 'MAE', 'R²', 'Training (s)']}
              rows={archive.seeds.map((r) => [
                shortNames[r.model],
                r.seed,
                f(r.rmse),
                f(r.mae),
                f(r.r2, 3),
                f(r.train_seconds),
              ])}
            />
          </Panel>
          <Panel
            title="Error by remaining-life horizon"
            note="Official test · three-seed mean RMSE in cycles"
          >
            <Table
              heads={[
                'Physical RUL',
                'Engines',
                ...modelIds.map((id) => shortNames[id]),
              ]}
              rows={[
                ['near_failure', '≤ 30 cycles'],
                ['mid_horizon', '31–125 cycles'],
                ['above_cap', '> 125 cycles'],
              ].map(([h, label]) => {
                const rows = archive.horizons.filter((r) => r.horizon === h)
                return [
                  label,
                  rows[0].engines,
                  ...modelIds.map((id) =>
                    f(rows.find((r) => r.model === id)!.rmse_mean),
                  ),
                ]
              })}
            />
          </Panel>
        </>
      ) : tab === 'Cross-validation' ? (
        <Panel
          title="Engine-level cross-validation"
          note="Training engines only · one simulated cutoff per engine · pooled out-of-fold score and three held-out folds"
        >
          <Table
            heads={['Model', 'Fold', 'Engines', 'RMSE', 'MAE', 'R²']}
            rows={archive.cv.map((r) => [
              shortNames[r.model],
              r.fold === 'oof' ? 'Pooled' : r.fold,
              r.n,
              f(r.rmse),
              f(r.mae),
              f(r.r2, 3),
            ])}
          />
        </Panel>
      ) : tab === 'Search trials' ? (
        <Panel
          title="Equal-budget hyperparameter search"
          note="Six grid and six random candidates. Each uses the same three folds. Selection minimizes pooled RMSE."
        >
          <Table
            heads={[
              'Trial',
              'Initial LR',
              'Batch',
              'RMSE',
              'MAE',
              'R²',
              'Training (s)',
            ]}
            rows={archive.trials.map((r) => [
              r.model,
              Number(r.learning_rate.toPrecision(5)),
              r.batch_size,
              f(r.rmse),
              f(r.mae),
              f(r.r2, 3),
              f(r.training_seconds),
            ])}
          />
        </Panel>
      ) : (
        <Panel
          title="Training loss by epoch"
          note="Full-training checkpoints · MSE on capped training targets"
          action={
            <label>
              Seed
              <select
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
              >
                {[34, 83, 137].map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
          }
        >
          <Plot
            data={learning}
            x="Epoch"
            series={modelIds.map((id) => shortNames[id])}
            unit="Training MSE (cycles²)"
          />
          <details className="format">
            <summary>Epoch values</summary>
            <Table
              heads={['Epoch', ...modelIds.map((id) => shortNames[id])]}
              rows={learning.map((r) => [
                r.Epoch,
                ...modelIds.map((id) => f(r[shortNames[id]])),
              ])}
            />
          </details>
        </Panel>
      )}
      <p className="source-note">
        Archived research metrics. Live model outputs are available in RUL
        Prediction.
      </p>
    </>
  )
}
