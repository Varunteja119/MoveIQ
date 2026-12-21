import { useCallback, useEffect, useMemo, useState } from 'react'
import ReactECharts from 'echarts-for-react'
import CityMap from './CityMap'
import type { RankingRecord } from './CityMap'

type Point = {zone_id:number; zone_name:string; borough:string; hours_ahead:number; target_timestamp:string; predicted_demand:number}
type Result = {coverage:{forecast_origin:string;timezone:string};data:Point[]}

export default function ForecastMap() {
  const [result,setResult] = useState<Result|null>(null)
  const [hour,setHour] = useState(1)
  const [playing,setPlaying] = useState(false)
  const [selected,setSelected] = useState<{id:number;name:string;borough:string}|null>(null)
  const [loading,setLoading] = useState(false)
  const [error,setError] = useState('')
  const [requestedOrigin,setRequestedOrigin] = useState('')
  const [query,setQuery] = useState<{asOf:string; seq:number}|null>(null)
  const selectZone = useCallback((zone:{id:number;name:string;borough:string})=>setSelected(zone), [])
  useEffect(()=>{
    if(!query) return
    const controller = new AbortController()
    const params = new URLSearchParams()
    if (query.asOf) params.set('as_of',query.asOf.replace('T',' '))
    fetch('/api/v1/forecasts/map?'+params,{signal:controller.signal})
      .then(async r=>{
        if(!r.ok) {
          const body = await r.json().catch(()=>({}))
          throw Error(typeof body.detail==='string'?body.detail:'Zone forecast unavailable')
        }
        return r.json() as Promise<Result>
      })
      .then(data=>{if(!controller.signal.aborted) setResult(data)})
      .catch(e=>{if(!controller.signal.aborted) setError(e instanceof Error?e.message:'Zone forecast unavailable')})
      .finally(()=>{if(!controller.signal.aborted)setLoading(false)})
    return ()=>controller.abort()
  },[query])
  useEffect(()=>{
    if (!playing) return
    const timer = window.setInterval(()=>setHour(h=>h%24+1),1000)
    return ()=>window.clearInterval(timer)
  },[playing])
  const rankings = useMemo<RankingRecord[]>(()=> (result?.data ?? []).filter(p=>p.hours_ahead===hour).map(p=>({location_id:p.zone_id,zone_name:p.zone_name,borough:p.borough,trip_count:p.predicted_demand})),[result,hour])
  const max = useMemo(()=>Math.max(1,...(result?.data??[]).map(p=>p.predicted_demand)),[result])
  const label = result?.data.find(p=>p.hours_ahead===hour)?.target_timestamp.replace('T',' ') ?? ''
  const zoneSeries=(result?.data??[]).filter(p=>p.zone_id===selected?.id).sort((a,b)=>a.hours_ahead-b.hours_ahead)
  return <section className="city-section" style={{marginTop:24}}>
    <div className="section-heading"><div><strong className="section-title">ZONE DEMAND FORECAST</strong><p>Explore predicted pickups by taxi zone over the next 24 hours.</p></div></div>
    <form className="dashboard-filters" onSubmit={e=>{e.preventDefault();setLoading(true);setError('');setPlaying(false);setResult(null);setSelected(null);setHour(1);setQuery({asOf:requestedOrigin,seq:Date.now()})}}>
      <label>Forecast origin (optional, New York time; 00, 06, 12 or 18 hours)<input type="datetime-local" value={requestedOrigin} onChange={e=>setRequestedOrigin(e.target.value)} step={21600}/></label>
      <button type="submit" className="date-selector" disabled={loading}>{loading?'Generating zone forecasts…':'Load zone forecast'}</button>
    </form>
    {error && <p role="alert" className="map-error-inline">{error}</p>}
    {result && <>
      <div className="dashboard-filters"><label>Forecast hour {hour}/24 · {label}<input type="range" min={1} max={24} value={hour} onChange={e=>setHour(Number(e.target.value))}/></label><button className="date-selector" type="button" onClick={()=>setPlaying(v=>!v)}>{playing?'Pause':'Play 24 hours'}</button></div>
      <p className="page-description">Origin: {result.coverage.forecast_origin} · {result.coverage.timezone} · Fixed color scale: 0–{Math.ceil(max).toLocaleString()} pickups per hour. This is a model forecast, not live observations.</p>
      <CityMap layer="Predicted demand" rankings={rankings} period={label} scaleMax={max} onZoneSelect={selectZone}/>
      {selected && zoneSeries.length>0 && <div style={{paddingTop:20}}>
        <h3>{selected.name} · 24-hour forecast</h3>
        <ReactECharts style={{height:250}} option={{
          tooltip:{trigger:'axis'}, grid:{left:55,right:20,top:20,bottom:40},
          xAxis:{type:'category',data:zoneSeries.map(p=>p.target_timestamp.slice(11,16)),axisLabel:{color:'#b4c7d8'}},
          yAxis:{type:'value',axisLabel:{color:'#b4c7d8'}},
          series:[{type:'line',name:'Predicted pickups',data:zoneSeries.map(p=>Math.round(p.predicted_demand)),itemStyle:{color:'#31d7f5'}}]
        }}/>
      </div>}
    </>}
  </section>
}
