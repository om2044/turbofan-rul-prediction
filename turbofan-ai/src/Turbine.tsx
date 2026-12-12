// Original vector schematic. Elliptical sections project a fan, compressor and exhaust onto an axial datum.
const stations = [
  [0, 75],
  [8, 79],
  [18, 80],
  [42, 81],
  [70, 77],
  [78, 74],
  [85, 64],
  [102, 61],
  [130, 57],
  [150, 53],
  [169, 48],
  [178, 43],
  [196, 39],
  [206, 40],
  [234, 34],
  [249, 27],
  [273, 22],
  [280, 22],
]
function point(x: number, r: number, t: number) {
  return [
    112 + x + 0.39 * r * Math.cos(t),
    122 - 0.115 * x + r * Math.sin(t) + 0.12 * r * Math.cos(t),
  ]
}
const path = (points: number[][], close = false) =>
  'M' +
  points.map((p) => p.map((v) => v.toFixed(2)).join(',')).join(' L') +
  (close ? ' Z' : '')
function ring(x: number, r: number, a = 0, b = 2 * Math.PI) {
  return path(
    Array.from({ length: 73 }, (_, k) => point(x, r, a + ((b - a) * k) / 72)),
  )
}
export default function Turbine() {
  return (
    <svg
      className="turbine"
      viewBox="13 6 440 203"
      role="img"
      aria-label="Original wireframe cutaway of a turbofan showing fan blades, compressor stages and exhaust"
    >
      <defs>
        <pattern
          id="draft"
          width="18"
          height="18"
          patternUnits="userSpaceOnUse"
        >
          <path d="M18 0H0V18" fill="none" stroke="#294253" strokeWidth=".55" />
        </pattern>
      </defs>
      <rect
        x="15"
        y="6"
        width="435"
        height="201"
        fill="url(#draft)"
        opacity=".55"
      />
      <g fill="none" stroke="#477485" strokeWidth=".7">
        <path d="M36 131L417 88" strokeDasharray="5 4" />
        {stations.map(([x, r]) => (
          <path key={x} d={ring(x, r)} />
        ))}
        {Array.from({ length: 20 }, (_, k) => (
          <path
            key={k}
            d={path(stations.map(([x, r]) => point(x, r, (k * Math.PI) / 10)))}
          />
        ))}
      </g>
      <g stroke="#8ab5c1" strokeWidth=".85" fill="#142c38">
        {[
          [81, 64],
          [97, 61],
          [111, 59],
          [125, 56],
          [141, 52],
          [158, 48],
          [177, 41],
          [190, 39],
          [207, 37],
          [220, 35],
          [235, 33],
          [250, 28],
        ].map(([x, r], i) => (
          <g key={x}>
            <path
              d={
                ring(x, r, -1.5, 1.6) +
                ' L' +
                point(x + 4, r, 1.6).join(',') +
                ' ' +
                ring(x + 4, r, 1.6, -1.5).replace('M', 'L') +
                ' Z'
              }
            />
            {Array.from({ length: 13 }, (_, j) => (
              <path
                key={j}
                fill="none"
                opacity={0.8}
                d={path([
                  point(x, r, j * 0.22 - 1.4),
                  point(x + 5, r, j * 0.22 - 1.27),
                ])}
              />
            ))}
            <path
              fill="none"
              stroke={i % 3 === 0 ? '#b9e6e8' : '#7196a8'}
              d={ring(x, r)}
            />
          </g>
        ))}
      </g>
      <g fill="none" stroke="#a4cbd1">
        {[0, 5, 11, 17, 53, 68, 76, 273, 280].map((x) => (
          <path
            key={x}
            d={ring(x, x > 260 ? 22 : x > 40 ? 78 : 76)}
            strokeWidth={x === 0 ? 2 : 0.95}
          />
        ))}
      </g>
      <path d={ring(0, 71)} fill="#0d202d" stroke="#c0e7e9" strokeWidth="1.4" />
      <g stroke="#96cbd0" strokeWidth=".75">
        {Array.from({ length: 30 }, (_, i) => {
          const t = (i * Math.PI) / 15
          return (
            <path
              key={i}
              fill={i % 3 === 0 ? '#2a4f5b' : '#193746'}
              d={path(
                [
                  point(0, 13, t),
                  point(0, 37, t + 0.13),
                  point(0, 68, t + 0.36),
                  point(0, 70, t + 0.5),
                  point(0, 36, t + 0.3),
                  point(0, 13, t + 0.15),
                ],
                true,
              )}
            />
          )
        })}
      </g>
      <path d={ring(-2, 14)} fill="#396272" stroke="#b6dfe2" />
      <path d={ring(-5, 8)} fill="#18303e" stroke="#83b8c2" />
      <g fill="none" stroke="#60cecf" strokeWidth=".85">
        <path d="M122 58l-16-28H53m226 38 15-33h48m25 75 11 26h33" />
        <circle cx="122" cy="58" r="2" />
        <circle cx="279" cy="68" r="2" />
        <circle cx="367" cy="110" r="2" />
      </g>
      <g fill="#91b7c3" fontFamily="monospace" fontSize="7.3" letterSpacing="1">
        <text x="51" y="25">
          FAN
        </text>
        <text x="295" y="30">
          CORE
        </text>
        <text x="380" y="150">
          NOZZLE
        </text>
      </g>
    </svg>
  )
}
