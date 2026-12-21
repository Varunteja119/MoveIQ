import { useState } from 'react'
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Compass,
  History,
  TrendingUp,
} from 'lucide-react'
import './App.css'
import DashboardPage from './pages/DashboardPage'
import PatternsPage from './pages/PatternsPage'
import HistoricalInsights from './pages/HistoricalInsights'
import ForecastPage from './pages/ForecastPage'
import CopilotPage from './pages/CopilotPage'

const navigation = [
  { id: 'explore', label: 'Explore', icon: Compass },
  { id: 'patterns', label: 'Patterns', icon: BarChart3 },
  { id: 'historical', label: 'Historical Insights', icon: History },
  { id: 'forecast', label: 'Forecast', icon: TrendingUp },
  { id: 'copilot', label: 'AI Copilot', icon: BrainCircuit },
]

function App() {
  const [activePage, setActivePage] = useState('explore')
  const [selectedZone, setSelectedZone] = useState({
    id: 161,
    name: 'Midtown Center',
    borough: 'Manhattan',
  })

  const pageTitle =
    navigation.find((item) => item.id === activePage)?.label ?? 'Explore'

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <Activity size={21} strokeWidth={2.2} />
          </div>
          <div className="brand-copy">
            <span className="brand-name">MOVE<span>IQ</span></span>
            <span className="brand-caption">MOBILITY INTELLIGENCE</span>
          </div>
        </div>

        <div className="sidebar-section">
          <span className="section-label">WORKSPACE</span>
          <nav className="main-nav" aria-label="Main navigation">
            {navigation.map(({ id, label, icon: Icon }) => (
              <button
                className={`nav-item ${activePage === id ? 'active' : ''}`}
                key={id}
                onClick={() => setActivePage(id)}
                type="button"
              >
                <Icon size={18} />
                <span>{label}</span>
                {id === 'copilot' && <span className="nav-new">AI</span>}
              </button>
            ))}
          </nav>
        </div>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot" />
            <span>Historical analytics workspace</span>
          </div>
          <div className="profile">
            <div className="profile-avatar">M</div>
            <div className="profile-copy">
              <strong>MoveIQ Workspace</strong>
              <span>NYC taxi data</span>
            </div>
          </div>
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div className="breadcrumb">
            <span>WORKSPACE</span>
            <span className="breadcrumb-slash">/</span>
            <strong>{pageTitle.toUpperCase()}</strong>
          </div>
          <div className="topbar-actions">
            <div className="dataset-status">
              <span className="status-dot" />
              HISTORICAL DATA
            </div>
          </div>
        </header>

        <div className="content">
          {activePage === 'forecast' ? <ForecastPage /> : activePage === 'copilot' ? <CopilotPage /> : activePage === 'patterns' ? <PatternsPage /> :
            activePage === 'historical' ? (
              <HistoricalInsights
                initialZoneId={selectedZone.id}
                onZoneChange={(id) => setSelectedZone((current) => ({ ...current, id }))}
              />
            ) : <DashboardPage
              onZoneSelect={setSelectedZone}
              onViewHistorical={() => setActivePage('historical')}
              onOpenCopilot={() => setActivePage('copilot')}
            />}
        </div>
      </section>
    </main>
  )
}

export default App


