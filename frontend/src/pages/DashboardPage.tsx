import { useEffect, useState } from 'react'
import { Activity, ArrowUpRight, BrainCircuit, Clock3, MapPin, TrendingUp, Zap } from 'lucide-react'
import CityMap from '../components/CityMap'
import type { RankingRecord } from '../components/CityMap'

type DashboardData = {
  start_date: string
  end_date: string
  coverage_start: string
  coverage_end: string
  location_role: string
  total_trips: number
  zone_count: number
  valid_fare_trips: number
  change_pct: number | null
  previous_start: string | null
  previous_end: string | null
  zones: RankingRecord[]
}

type Filters = { start: string; end: string; borough: string; layer: string }
const initial: Filters = {start:'', end:'', borough:'', layer:'Pickup demand'}
type Props = {
  onZoneSelect: (zone: {id:number;name:string;borough:string}) => void
  onViewHistorical: () => void
  onOpenCopilot: () => void
}
const count = (n: number | undefined) => n === undefined ? '—' : n.toLocaleString('en-US')

export default function DashboardPage({onZoneSelect,onViewHistorical,onOpenCopilot}: Props) {
  const [draft, setDraft] = useState(initial)
  const [applied, setApplied] = useState(initial)
  const [data, setData] = useState<DashboardData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    const params = new URLSearchParams({location_role:applied.layer === 'Dropoff demand' ? 'dropoff' : 'pickup'})
    if(applied.start) params.set('start_date',applied.start)
    if(applied.end) params.set('end_date',applied.end)
    if(applied.borough) params.set('borough',applied.borough)
    fetch('/api/v1/historical/dashboard?' + params, {signal:controller.signal})
      .then(async res => {
        if (!res.ok) {
          const body = await res.json().catch(() => ({}))
          throw new Error(typeof body.detail === 'string' ? body.detail : 'Dashboard request failed')
        }
        return res.json() as Promise<DashboardData>
      })
      .then(result => {
        if (controller.signal.aborted) return
        setData(result)
        setDraft(previous=>({...previous,start:previous.start || result.start_date,end:previous.end || result.end_date}))
      })
      .catch(err => { if (!controller.signal.aborted) setError(err instanceof Error ? err.message : 'Dashboard request failed') })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  },[applied])

  const top = data?.zones[0]
  const role = data?.location_role === 'dropoff' ? 'Drop-off' : 'Pickup'
  const period = data ? data.start_date + ' – ' + data.end_date : 'Historical'
  const change = data?.change_pct
  return <>
    <div className="page-heading">
      <div><h1>The city, <span>in motion.</span></h1><p className="page-description">Explore New York taxi demand by period and borough.</p></div>
    </div>
    <form className="dashboard-filters" onSubmit={e=>{e.preventDefault();setLoading(true);setError('');setData(null);setApplied({...draft})}}>
      <label>Start date<input type="date" required min={data?.coverage_start} max={data?.coverage_end} value={draft.start} onChange={e=>setDraft({...draft,start:e.target.value})}/></label>
      <label>End date<input type="date" required min={draft.start || data?.coverage_start} max={data?.coverage_end} value={draft.end} onChange={e=>setDraft({...draft,end:e.target.value})}/></label>
      <label>Borough<select value={draft.borough} onChange={e=>setDraft({...draft,borough:e.target.value})}><option value="">All boroughs</option>{['Manhattan','Queens','Brooklyn','Bronx','Staten Island','EWR','Unknown'].map(b=><option key={b}>{b}</option>)}</select></label>
      <label>Map layer<select value={draft.layer} onChange={e=>setDraft({...draft,layer:e.target.value})}>{['Pickup demand','Dropoff demand','Zone rankings'].map(l=><option key={l}>{l}</option>)}</select></label>
      <button type="submit" className="date-selector" disabled={loading}>Apply filters</button>
    </form>
    {error && <p role="alert" className="map-error-inline">{error} <button type="button" onClick={()=>{setError('');setLoading(true);setApplied({...applied})}}>Retry</button></p>}
    <section className="metrics-row" aria-label="Dataset overview" aria-busy={loading}>
      <article className="metric-card"><div className="metric-top"><span>{role.toUpperCase()} TRIPS</span><Activity size={16}/></div><div className="metric-value">{count(data?.total_trips)}</div><div className="metric-foot">{change != null ? (change >= 0 ? '+' : '')+change.toFixed(1)+'% vs previous equal-length period' : 'Previous period comparison unavailable'}</div></article>
      <article className="metric-card"><div className="metric-top"><span>{role.toUpperCase()} ZONES</span><MapPin size={16}/></div><div className="metric-value">{count(data?.zone_count)}</div><div className="metric-foot">Zones with records</div></article>
      <article className="metric-card"><div className="metric-top"><span>VALID FARE RECORDS</span><Zap size={16}/></div><div className="metric-value">{count(data?.valid_fare_trips)}</div><div className="metric-foot">Validated analytics records</div></article>
      <article className="metric-card accent-metric"><div className="metric-top"><span>TOP {role.toUpperCase()} ZONE</span><TrendingUp size={16}/></div><div className="metric-value metric-name">{top?.zone_name ?? '—'}</div><div className="metric-foot">{top ? count(top.trip_count)+' trips · '+top.borough : 'No zone selected'}</div></article>
    </section>
    <section className="city-section">
      <div className="section-heading"><div><strong className="section-title">CITY INTELLIGENCE</strong><p>{period} · {applied.borough || 'All boroughs'}</p></div></div>
      <CityMap layer={applied.layer} rankings={data?.zones ?? []} period={period} loading={loading} onZoneSelect={onZoneSelect} onViewHistorical={onViewHistorical}/>
    </section>
    <section className="bottom-grid">
      <article className="insight-card"><div className="card-heading"><div><span className="section-title">PERIOD COMPARISON</span><p>Change in trips</p></div><TrendingUp size={17}/></div><div className="insight-main"><strong>{change == null ? '—' : (change >= 0 ? '+' : '') + change.toFixed(1) + '%'}</strong></div><div className="insight-foot">{data?.previous_start ? data.previous_start+' – '+data.previous_end : 'No complete previous period'}</div></article>
      <article className="copilot-card"><div className="copilot-icon"><BrainCircuit size={20}/></div><div className="copilot-copy"><span className="section-title">MOVEIQ COPILOT</span><p>Ask the city a question.</p><span>Investigate patterns using natural language.</span></div><button type="button" className="copilot-action" onClick={onOpenCopilot} aria-label="Open AI Copilot"><ArrowUpRight size={18}/></button></article>
    </section>
    <footer className="workspace-footer"><span><Clock3 size={13}/> DATA COVERAGE: {data ? data.coverage_start+' – '+data.coverage_end : 'Loading'}</span><span>NYC TLC YELLOW TAXI DATASET</span></footer>
  </>
}
