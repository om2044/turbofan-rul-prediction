import type { ReactNode } from 'react'
import { ArrowUpRight, ChevronRight } from 'lucide-react'
export const colors = [
  '#61d9da',
  '#a5a0fa',
  '#efba70',
  '#74a7f4',
  '#d189bd',
  '#91c885',
]
export function Title({
  tag,
  title,
  children,
}: {
  tag: string
  title: string
  children?: ReactNode
}) {
  return (
    <header className="page-title">
      <div className="eyebrow">
        <i />
        {tag}
      </div>
      <h1>{title}</h1>
      {children && <p>{children}</p>}
    </header>
  )
}
export function Panel({
  title,
  note,
  action,
  children,
}: {
  title: string
  note?: string
  action?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2>{title}</h2>
          {note && <p>{note}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  )
}
export function More({ to, children }: { to: string; children: ReactNode }) {
  return (
    <a className="more" href={'#' + to}>
      {children}
      <ChevronRight size={14} />
    </a>
  )
}
export function External({
  href,
  children,
}: {
  href: string
  children: ReactNode
}) {
  return (
    <a className="external" href={href} target="_blank" rel="noreferrer">
      {children}
      <ArrowUpRight size={14} />
    </a>
  )
}
export function Table({
  heads,
  rows,
}: {
  heads: string[]
  rows: (string | number)[][]
}) {
  return (
    <div className="table-wrap" tabIndex={0} aria-label={heads.join(', ')}>
      <table>
        <thead>
          <tr>
            {heads.map((h) => (
              <th key={h} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) =>
                j === 0 ? (
                  <th scope="row" key={j}>
                    {c}
                  </th>
                ) : (
                  <td key={j}>{c}</td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
