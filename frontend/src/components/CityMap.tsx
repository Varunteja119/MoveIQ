import { useEffect, useRef, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import { setWorkerUrl } from 'maplibre-gl'
import maplibreWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import 'maplibre-gl/dist/maplibre-gl.css'

setWorkerUrl(maplibreWorkerUrl)

type ZoneFeature = {
  type: 'Feature'
  geometry: { type: 'Polygon' | 'MultiPolygon'; coordinates: number[][][] | number[][][][] }
  properties: Record<string, unknown>
}
type ZoneCollection = { type: 'FeatureCollection'; features: ZoneFeature[] }
export type RankingRecord = {
  location_id: number
  zone_name: string
  borough: string
  trip_count: number
}
type ZoneSelection = { id: number; name: string; borough: string }
type CityMapProps = {
  layer: string
  rankings: RankingRecord[]
  period: string
  loading?: boolean
  scaleMax?: number
  onZoneSelect?: (zone: ZoneSelection) => void
  onViewHistorical?: () => void
}

function CityMap({ layer, rankings, period, loading, scaleMax, onZoneSelect, onViewHistorical }: CityMapProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<maplibregl.Map | null>(null)
  const [mapReady, setMapReady] = useState(false)
  const [zones, setZones] = useState<ZoneCollection | null>(null)
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [tableOpen, setTableOpen] = useState(false)
  const forecast = layer === 'Predicted demand'
  const sorted = [...rankings].sort((a, b) => b.trip_count - a.trip_count || a.location_id - b.location_id)
  const selected = sorted.find(r => r.location_id === selectedId)
  const kind = forecast ? 'Predicted pickups' : layer === 'Dropoff demand' ? 'Drop-off trips' : 'Pickup trips'

  useEffect(() => {
    if (!containerRef.current) return
    let map: maplibregl.Map | undefined
    let observer: ResizeObserver | undefined
    let fallbackTimer: number | undefined
    try {
      map = new maplibregl.Map({
        container: containerRef.current,
        style: 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
        center: [-73.95, 40.72], zoom: 9, minZoom: 8, maxZoom: 16,
      })
      const instance = map
      mapRef.current = instance
      instance.addControl(new maplibregl.NavigationControl({ showCompass: true }), 'top-right')
      instance.on('load', () => {
        instance.addSource('taxi-zones', { type: 'geojson', data: {type: 'FeatureCollection', features: []} })
        instance.addLayer({ id: 'zone-fill', type: 'fill', source: 'taxi-zones', paint: {'fill-color': '#254052', 'fill-opacity': .84} })
        instance.addLayer({ id: 'zone-outline', type: 'line', source: 'taxi-zones', paint: {'line-color': '#83b9d0', 'line-width': .85, 'line-opacity': .68} })
        instance.fitBounds([[-74.27, 40.49], [-73.68, 40.92]], {padding: 35, duration: 0})
        setMapReady(true)
      })
      instance.on('error', () => {
        if (!instance.getSource('taxi-zones')) setError('Map tiles unavailable. Use the zone table below.')
      })
      observer = new ResizeObserver(() => instance.resize())
      observer.observe(containerRef.current)
    } catch {
      fallbackTimer = window.setTimeout(() => setError('Interactive map unavailable on this browser. Zone data is available below.'), 0)
    }
    return () => { window.clearTimeout(fallbackTimer); observer?.disconnect(); map?.remove(); mapRef.current = null }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    fetch('/data/nyc-taxi-zones.geojson', {signal: controller.signal})
      .then(response => { if (!response.ok) throw new Error('Zone boundaries unavailable.'); return response.json() as Promise<ZoneCollection> })
      .then(result => { if (!controller.signal.aborted) setZones(result) })
      .catch(() => { if (!controller.signal.aborted) setError('Zone boundaries unavailable. Use the zone table below.') })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !mapReady || !zones) return
    const ranked = [...rankings].sort((a,b) => b.trip_count - a.trip_count || a.location_id - b.location_id)
    const byId = new Map(ranked.map((r,i) => [r.location_id, {...r, rank: i+1}]))
    const features = zones.features.map(feature => {
      const r = byId.get(Number(feature.properties.locationid))
      return {...feature, properties: {...feature.properties, trip_count: r?.trip_count ?? 0, rank: r?.rank ?? 0, has_data: Boolean(r)}}
    })
    const max = Math.max(1, scaleMax ?? 0, ...ranked.map(r => r.trip_count))
    const source = map.getSource('taxi-zones') as maplibregl.GeoJSONSource
    source.setData({type:'FeatureCollection', features} as never)
    map.setPaintProperty('zone-fill', 'fill-color', layer === 'Zone rankings'
      ? ['case', ['==', ['get','has_data'], false], '#202b38', ['<=',['get','rank'],10], '#27c9e8', ['<=',['get','rank'],25], '#287fa8', '#254052']
      : ['case', ['==',['get','has_data'],false], '#202b38', ['interpolate',['linear'],['get','trip_count'],0,'#142536',max*.15,'#15506a',max*.4,'#147e9b',max*.7,'#22b8d2',max,'#9bf2ff']])
    const click = (event: maplibregl.MapLayerMouseEvent) => {
      const id = Number(event.features?.[0]?.properties?.locationid)
      const record = byId.get(id)
      if (!record) return
      setSelectedId(id)
      onZoneSelect?.({id, name:record.zone_name, borough:record.borough})
    }
    map.on('click','zone-fill',click)
    return () => { map.off('click','zone-fill',click) }
  }, [layer, rankings, mapReady, zones, scaleMax, onZoneSelect])

  return <div className="zone-map-shell">
    <div className="map-stage real-map-stage" style={error ? {minHeight: 155, height: 155} : undefined}>
      <div className="map-canvas" ref={containerRef} style={error ? {visibility:'hidden'} : undefined} />
      <div className="map-data-status"><span className="map-status-dot" />{loading ? 'LOADING ZONE DATA' : period}</div>
      {error ? <div role="status" className="map-error">{error}</div> : <div className="map-legend real-map-legend"><span className="legend-gradient" /><span>{layer === 'Zone rankings' ? 'OTHER ZONES' : 'LOW'}</span><span className="legend-gradient-high" /><span>{layer === 'Zone rankings' ? 'TOP 10' : 'HIGH DEMAND'}</span></div>}
      {!error && selected && <aside className="zone-inspector">
        <button className="zone-inspector-close" type="button" onClick={() => setSelectedId(null)} aria-label="Close zone details">×</button>
        <strong>{selected.zone_name}</strong><span className="zone-inspector-borough">{selected.borough} · {selected.location_id}</span>
        <strong className="zone-inspector-trips">{selected.trip_count.toLocaleString('en-US',{maximumFractionDigits:0})}</strong>
        <span className="zone-inspector-caption">{kind} · {period}</span>
        {onViewHistorical && <button className="zone-inspector-history" type="button" onClick={onViewHistorical}>View historical insights</button>}
      </aside>}
    </div>
    {!error && <button type="button" className="date-selector" onClick={() => setTableOpen(v => !v)} aria-expanded={tableOpen}>{tableOpen ? 'Hide zone table' : 'View zone table'}</button>}
    {(error || tableOpen) && <div className="zone-table-wrap">
      <table className="zone-table"><thead><tr><th>Zone</th><th>Borough</th><th>{kind}</th></tr></thead>
        <tbody>{sorted.map(r => <tr key={r.location_id}><td><button type="button" onClick={() => {setSelectedId(r.location_id); onZoneSelect?.({id:r.location_id,name:r.zone_name,borough:r.borough})}}>{r.zone_name}</button></td><td>{r.borough}</td><td>{r.trip_count.toLocaleString('en-US',{maximumFractionDigits:0})}</td></tr>)}</tbody>
      </table>{!sorted.length && <p>{loading ? 'Loading…' : 'No matching zone records.'}</p>}
      {error && selected && onViewHistorical && <button type="button" className="date-selector" onClick={onViewHistorical}>View {selected.zone_name} historical insights</button>}
    </div>}
  </div>
}

export default CityMap
