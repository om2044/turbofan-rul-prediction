import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { readCsv, sensors, synthetic, windowAt, manifest } from '../src/data.ts'
import { parseCsv, standardize } from '../public/inference.js'
const fixtures = JSON.parse(
  await readFile(
    new URL('../../deployment/evidence/fixtures.json', import.meta.url),
  ),
)
const header = ['cycle', ...sensors]
const data = fixtures.cases[0].rows.map((row, i) => [101 + i, ...row])
const csv = (h, rows) => [h, ...rows].map((row) => row.join(',')).join('\n')
test('all archived synthetic windows reproduce the Python float32 inputs exactly', () => {
  for (const f of fixtures.cases) {
    const source = csv(
      header,
      f.rows.map((r, i) => [i + 1, ...r]),
    )
    const parsed = readCsv(source)
    assert.deepEqual(parsed.rows, parseCsv(source, manifest).rows)
    assert.deepEqual([...standardize(parsed.rows, manifest)], f.tensor)
  }
})
test('BOM, reversed columns, CRLF, exponent notation and a shifted first cycle', () => {
  const rows = data.map((r, i) =>
    r.map((n, j) => (j === 1 && i === 0 ? n.toExponential() : n)).reverse(),
  )
  const p = readCsv(
    '\uFEFF' + csv([...header].reverse(), rows).replaceAll('\n', '\r\n'),
  )
  assert.equal(p.first, 101)
  assert.deepEqual(p.rows, fixtures.cases[0].rows)
})
for (const [name, source] of Object.entries({
  'short trajectory': csv(header, data.slice(1)),
  'missing column': csv(header.slice(1), data),
  'duplicate sensor': csv(['cycle', sensors[1], ...sensors.slice(1)], data),
  'extra column': csv([...header, 'motor'], data),
  'missing cell': csv(header, [data[0].slice(1), ...data.slice(1)]),
  'empty cell': csv(header, [[101, '', ...data[0].slice(2)], ...data.slice(1)]),
  NaN: csv(header, [[101, 'NaN', ...data[0].slice(2)], ...data.slice(1)]),
  infinite: csv(header, [
    [101, '1e999', ...data[0].slice(2)],
    ...data.slice(1),
  ]),
  'quoted value': csv(header, [
    [101, '"1"', ...data[0].slice(2)],
    ...data.slice(1),
  ]),
  gap: csv(header, [data[0], ...data.slice(2), data.at(-1)]),
  'zero cycle': csv(header, [[0, ...data[0].slice(1)], ...data.slice(1)]),
  'fractional cycle': csv(header, [
    [1.5, ...data[0].slice(1)],
    ...data.slice(1),
  ]),
  'reversed rows': csv(header, [...data].reverse()),
  'duplicate cycle': csv(header, [data[0], ...data]),
  'row limit': csv(header, Array(25001).fill(data[0])),
})) {
  test('rejects ' + name, () => assert.throws(() => readCsv(source)))
}
test('window ends at the chosen cycle and cannot include future rows', () => {
  const e = synthetic(1)
  assert.deepEqual(windowAt(e, 31), e.rows.slice(1, 31))
  for (const end of [29, 151, 31.2]) assert.throws(() => windowAt(e, end))
})
test('examples are deterministic and distinct', () => {
  assert.deepEqual(synthetic(1), synthetic(1))
  assert.notDeepEqual(synthetic(1).rows[0], synthetic(2).rows[0])
})
test('float32 overflow is rejected', () =>
  assert.throws(() =>
    standardize(
      data.map(() => sensors.map(() => 1e200)),
      manifest,
    ),
  ))
