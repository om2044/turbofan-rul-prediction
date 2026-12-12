import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { colors } from './UI'
type Pt = Record<string, number>
export default function Plot({
  data,
  x,
  series,
  band,
  unit,
}: {
  data: Pt[]
  x: string
  series: string[]
  band?: [number, number]
  unit: string
}) {
  return (
    <div className="plot">
      <div className="plot-unit">{unit}</div>
      <ResponsiveContainer width="100%" height={240} minWidth={0}>
        <LineChart
          data={data}
          margin={{ top: 9, right: 16, left: 0, bottom: 4 }}
          accessibilityLayer
        >
          <CartesianGrid
            stroke="#2b3846"
            strokeDasharray="3 5"
            vertical={false}
          />
          <XAxis
            dataKey={x}
            type="number"
            domain={['dataMin', 'dataMax']}
            allowDecimals={false}
            minTickGap={32}
            stroke="#95a5b6"
            tickLine={false}
            axisLine={false}
            tickMargin={9}
            fontSize={11}
          />
          <YAxis
            width={49}
            domain={['auto', 'auto']}
            stroke="#95a5b6"
            tickLine={false}
            axisLine={false}
            tickMargin={6}
            tickFormatter={(n) =>
              Math.abs(n) >= 1000
                ? Number((n / 1000).toFixed(1)) + 'k'
                : Number(n.toFixed(2)).toString()
            }
            fontSize={11}
          />
          <Tooltip
            formatter={(v) =>
              typeof v === 'number' ? Number(v.toFixed(4)) : String(v)
            }
            labelFormatter={(n) => x + ' ' + n}
            contentStyle={{
              background: '#172331',
              border: '1px solid #425466',
              borderRadius: 5,
              color: '#e6eff4',
            }}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {band && (
            <ReferenceArea
              x1={band[0]}
              x2={band[1]}
              fill="#56d5d7"
              fillOpacity={0.12}
              stroke="#5fc6c9"
              strokeOpacity={0.55}
            />
          )}
          {series.map((s, i) => (
            <Line
              key={s}
              type="linear"
              dataKey={s}
              stroke={colors[i % colors.length]}
              strokeWidth={2}
              dot={data.length === 1}
              activeDot={{ r: 4 }}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
