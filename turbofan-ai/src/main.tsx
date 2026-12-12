import { lazy, Suspense, useEffect, useState, useSyncExternalStore } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  BookOpen,
  ChartColumnIncreasing,
  ChevronRight,
  Cpu,
  Fan,
  FlaskConical,
  Layers3,
  LayoutDashboard,
  Menu,
  PanelLeft,
  Radio,
  ShieldCheck,
  X,
} from 'lucide-react'
import Overview from './Overview'
import { synthetic, type Engine } from './data'
import './styles.css'
const Workbench = lazy(() => import('./Workbench'))
const Benchmark = lazy(() => import('./Benchmark'))
const About = lazy(() => import('./About'))
const routes = [
  { id: 'overview', label: 'Overview', Icon: LayoutDashboard },
  { id: 'explorer', label: 'Engine Explorer', Icon: Activity },
  { id: 'prediction', label: 'RUL Prediction', Icon: Cpu },
  { id: 'benchmark', label: 'Model Benchmark', Icon: ChartColumnIncreasing },
  { id: 'about', label: 'About', Icon: BookOpen },
]
function route() {
  const id = location.hash.slice(1)
  return routes.some((r) => r.id === id) ? id : 'overview'
}
function subscribeRoute(listener: () => void) {
  window.addEventListener('hashchange', listener)
  return () => window.removeEventListener('hashchange', listener)
}
function App() {
  const page = useSyncExternalStore(subscribeRoute, route)
  const [open, setOpen] = useState(false)
  const [engines, setEngines] = useState<Engine[]>(() => [
      synthetic(1),
      synthetic(2),
    ]),
    [chosen, choose] = useState('demo-1'),
    [cycle, setCycle] = useState(90)
  useEffect(() => {
    setOpen(false)
    window.scrollTo(0, 0)
    document.title = routes.find((r) => r.id === page)!.label + ' · Turbofan AI'
  }, [page])
  useEffect(() => {
    if (!open) return
    const close = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    addEventListener('keydown', close)
    return () => removeEventListener('keydown', close)
  }, [open])
  const engine = engines.find((e) => e.id === chosen)!
  function select(e: Engine) {
    choose(e.id)
    setCycle(e.first + e.rows.length - 1)
  }
  function loadDemo() {
    choose('demo-1')
    setCycle(90)
  }
  return (
    <div className="shell">
      <a
        className="skip"
        href="#main"
        onClick={(e) => {
          e.preventDefault()
          document.getElementById('main')?.focus()
        }}
      >
        Skip to content
      </a>
      {open && (
        <button
          aria-label="Close navigation"
          className="scrim"
          onClick={() => setOpen(false)}
        />
      )}
      <aside className={'sidebar ' + (open ? 'shown' : '')}>
        <a href="#overview" className="brand" onClick={() => setOpen(false)}>
          <span className="brandmark">
            <Fan size={28} />
          </span>
          <div>
            Turbofan <b>AI</b>
            <small>Predictive Maintenance Lab</small>
          </div>
        </a>
        <div className="navtitle">Workspace</div>
        <nav aria-label="Main navigation">
          {routes.map(({ id, label, Icon }) => (
            <a
              href={'#' + id}
              key={id}
              aria-current={page === id ? 'page' : undefined}
              className={page === id ? 'active' : ''}
              onClick={() => setOpen(false)}
            >
              <Icon size={18} />
              {label}
              {page === id && <i />}
            </a>
          ))}
        </nav>
        <div className="sidefoot">
          <div className="chip-icon">
            <ShieldCheck size={18} />
          </div>
          <div>
            Local processing<small>Browser-only inference</small>
          </div>
        </div>
      </aside>
      <div className="frame">
        <header className="topbar">
          <button
            className="mobile-toggle"
            aria-expanded={open}
            aria-label={open ? 'Close menu' : 'Open menu'}
            onClick={() => setOpen(!open)}
          >
            {open ? <X /> : <Menu />}
          </button>
          <PanelLeft size={17} className="desktop-icon" />
          <span className="crumb">Workspace</span>
          <ChevronRight size={13} />
          <strong>{routes.find((r) => r.id === page)?.label}</strong>
          <div className="top-right">
            <span className="status-dot" /> Local workspace <i />
            <Layers3 size={14} /> FD001
          </div>
        </header>
        <main id="main" tabIndex={-1}>
          <Suspense fallback={<p role="status">Loading workspace…</p>}>
            {page === 'overview' ? (
              <Overview loadDemo={() => {
                loadDemo()
                location.hash = 'explorer'
              }} />
            ) : page === 'benchmark' ? (
              <Benchmark />
            ) : page === 'about' ? (
              <About />
            ) : (
              <Workbench
                key={page}
                prediction={page === 'prediction'}
                engines={engines}
                engine={engine}
                select={select}
                loadDemo={loadDemo}
                add={(batch) => {
                  setEngines((list) => [...list, ...batch])
                  select(batch[0])
                }}
                cycle={cycle}
                setCycle={setCycle}
              />
            )}
          </Suspense>
        </main>
        <footer>
          <FlaskConical size={14} /> Academic demonstration. This lab is not a
          certified aviation maintenance system.
          <Radio size={14} />
        </footer>
      </div>
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
