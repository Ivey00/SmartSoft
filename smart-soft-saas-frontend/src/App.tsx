import { createContext, useContext, useState, type ReactNode } from 'react';
import { NavLink, Route, Routes, useLocation } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { Activity, LayoutDashboard, Radio, FlaskConical, ChartNoAxesCombined, Database, ShieldCheck, Network, Settings2, RefreshCw, Bell, ChevronLeft, Menu, X, Cpu, Download, CircleHelp, PanelLeftClose } from 'lucide-react';
import { useApi, params } from './api';
import { preferredRun } from './modelUi';
import { Badge, ErrorState, Loading, date } from './components';
import type { Catalog, Dataset, Exploration, ModelRun, RunDetail, TaskId, ModelId, ModelInfo } from './contracts';
import { CommandCenter, Monitoring, PredictionLab, Comparison, Explorer, Intelligence, Connectivity, SystemInfo } from './pages';
import ThermalMonitoring from './ThermalMonitoring';
import { localHardwareAllowed } from './environment';

export interface Workspace {
  catalog: Catalog; modelId:ModelId; model:ModelInfo; setModelId:(id:ModelId)=>void; task: TaskId; dataset: Dataset; setTask:(id:TaskId)=>void;
  station: string; setStation:(v:string)=>void; range:string; setRange:(v:string)=>void;
  start:string; end:string; setStart:(v:string)=>void; setEnd:(v:string)=>void;
  query:string; run:ModelRun|undefined; runId:string; setRunId:(v:string)=>void;
  partition:string; setPartition:(v:string)=>void;
}
const Context=createContext<Workspace|null>(null);
export function useWorkspace() { const value=useContext(Context); if(!value)throw Error('Missing workspace');return value; }
export function useExploration(column?:string,offset=0) { const w=useWorkspace();return useApi<Exploration>(`explore?${w.query}&${params({column,offset})}`); }
export function usePredictions() { const w=useWorkspace();return useApi<RunDetail>(w.run?`runs/${w.run.run_id}?${w.query}&partition=${w.partition}`:null); }
const navigation=[
  {path:'/',name:'Command Center',icon:LayoutDashboard,group:'MONITOR'},
  {path:'/monitoring',name:'Sensor Monitoring',icon:Radio},
  {path:'/thermal',name:'Thermal Monitoring',icon:Activity},
  {path:'/explorer',name:'Data Explorer',icon:Database},
  {path:'/predictions',name:'Prediction Lab',icon:FlaskConical,group:'PREDICT'},
  {path:'/comparison',name:'Model Comparison',icon:ChartNoAxesCombined},
  {path:'/intelligence',name:'Sensor Intelligence',icon:ShieldCheck,group:'SUPERVISE'},
  {path:'/connectivity',name:'Edge & Connectivity',icon:Network},
  {path:'/system',name:'System Information',icon:Settings2,group:'WORKSPACE'},
];
export default function App(){
  const catalog=useApi<Catalog>('catalog');
  if(catalog.isPending)return <div className="boot"><Activity size={32}/><h1>Smart Sensors</h1><Loading label="Connecting to the local research backendÃ¢â‚¬Â¦"/></div>;
  if(catalog.error)return <div className="boot"><h1>Smart Sensors</h1><ErrorState error={catalog.error} retry={()=>catalog.refetch()}/><p className="muted">Start the local API with <code>.\.venv\Scripts\python.exe smart-soft-saas-backend\web_api.py</code></p></div>;
  return <WorkspaceApp catalog={catalog.data}/>;
}
function WorkspaceApp({catalog}:{catalog:Catalog}){
  const [task,changeTask]=useState<TaskId>('co'); const [chosenStation,setStation]=useState('');
  const [range,setRange]=useState('7d'); const [customStart,setStart]=useState('');const [customEnd,setEnd]=useState('');
  const [modelId,changeModel]=useState<ModelId>('lstm');const [runId,setRunId]=useState('');const [partition,setPartition]=useState('test');
  const [collapsed,setCollapsed]=useState(false); const [mobile,setMobile]=useState(false); const [alerts,setAlerts]=useState(false);
  const qc=useQueryClient();const location=useLocation(); const [refreshing,setRefreshing]=useState(false);
  const dataset=catalog.datasets.find(d=>d.id===task)!;
  const station=dataset.stations.includes(chosenStation)?chosenStation:dataset.stations[0]||'';
  const end=range==='custom'?customEnd:dataset.end;
  const n=range==='24h'?24:range==='7d'?168:range==='30d'?720:0;
  // Source timestamps are naive local historical hours. UTC arithmetic prevents DST shifts.
  const start=range==='custom'?customStart:n?new Date(new Date(`${dataset.end}Z`).getTime()-(n-1)*3600000).toISOString().slice(0,19):dataset.start;
  const model=catalog.models.find(m=>m.id===modelId)!;
  const available=catalog.runs.filter(r=>r.dataset_id===task&&r.model_id===modelId&&!r.smoke&&r.status==='COMPLETED');
  const run=available.find(r=>r.run_id===runId)||preferredRun(catalog.runs,modelId,task,partition);
  function setModelId(id:ModelId){changeModel(id);setRunId('');}
  function setTask(id:TaskId){changeTask(id);setStation('');setRunId('');setStart('');setEnd('');if(range==='custom')setRange('7d');}
  const query=params({dataset:task,station,start,end});
  const workspace={catalog,modelId,model,setModelId,task,dataset,setTask,station,setStation,range,setRange,start,end,setStart,setEnd,query,run,runId:run?.run_id||'',setRunId,partition,setPartition};
  const hardwareAllowed=localHardwareAllowed(catalog.capabilities);
  const visibleNavigation=navigation.filter(n=>hardwareAllowed||n.path!=='/connectivity');
  const current=visibleNavigation.find(n=>n.path===location.pathname);
  const notices=[{title:'Historical dataset mode',body:hardwareAllowed?'No physical sensor or MQTT broker is connected.':'Recorded datasets and saved experiments.'},{title:'Statistical flags require review',body:'Anomaly candidates are not confirmed sensor failures.'},...(!run?[{title:'Local model artifacts missing',body:`${model.label} code is available, but no completed local run is registered for this task.`}]:[]),...catalog.warnings.map(w=>({title:'Artifact integrity issue',body:`${w.path}: ${w.message}`}))];
  async function refresh(){setRefreshing(true);await qc.invalidateQueries();setRefreshing(false);}
  return <Context.Provider value={workspace}><div className={`app ${collapsed?'sidebar-collapsed':''}`}>
    {mobile&&<button className="nav-scrim" aria-label="Close navigation" onClick={()=>setMobile(false)}/>}
    <aside className={`sidebar ${mobile?'mobile-open':''}`}>
      <NavLink to="/" className="brand" onClick={()=>setMobile(false)}><span className="brand-mark"><Activity size={24}/></span><span className="brand-copy">smart<span>sensors</span><small>INDUSTRIAL INTELLIGENCE</small></span></NavLink>
      <div className="workspace-label"><span className="workspace-icon">S</span><div>Air Quality Research<small>SmartSoft workspace</small></div><Badge>{hardwareAllowed?'LOCAL':'CLOUD'}</Badge></div>
      <nav aria-label="Main navigation">{visibleNavigation.map(n=><div key={n.path}>{n.group&&<div className="nav-group">{n.group}</div>}<NavLink title={n.name} to={n.path} end={n.path==='/'} onClick={()=>setMobile(false)} className={({isActive})=>`nav-link ${isActive?'active':''}`}><n.icon size={18}/><span>{n.name}</span>{n.path==='/connectivity'&&<span className="nav-pending"/>}</NavLink></div>)}</nav>
      <div className="sidebar-bottom"><div className="local-status"><span className="status-dot"/><div>{hardwareAllowed?'Local API connected':'API connected'}<small>Historical datasets Ã‚Â· v{catalog.version}</small></div></div><button className="collapse-button" onClick={()=>setCollapsed(!collapsed)} aria-label={collapsed?'Expand sidebar':'Collapse sidebar'}><PanelLeftClose size={17}/><span>Collapse navigation</span></button><div className="researcher"><span className="avatar">SS</span><div>SmartSoft Team<small>Research workspace</small></div><CircleHelp size={16}/></div></div>
    </aside>
    <div className="main-shell"><header className="topbar"><div className="breadcrumb"><button className="icon-button mobile-menu" aria-label="Open navigation" onClick={()=>setMobile(true)}><Menu size={20}/></button><span className="desktop-crumb">Workspace</span><ChevronLeft className="crumb-divider" size={13}/><span>{current?.name||'Page not found'}</span></div><div className="topbar-right"><span className="historical-label"><span className="status-dot amber"/>{location.pathname==='/thermal'?'THERMAL WORKSPACE':'HISTORICAL DATA'}</span><div className="notice-wrap"><button className={`icon-button ${alerts?'selected':''}`} aria-label="View system notices" aria-expanded={alerts} onClick={()=>setAlerts(!alerts)}><Bell size={18}/><span className="notice-dot"/></button>{alerts&&<div className="notifications"><div className="notification-heading"><strong>System notices</strong><button className="icon-button" aria-label="Close notices" onClick={()=>setAlerts(false)}><X size={16}/></button></div>{notices.map(n=><div className="notice" key={n.title}><strong>{n.title}</strong><p>{n.body}</p></div>)}</div>}</div><span className="avatar small">SS</span></div></header>
      <main id="main-content"><div className="page-intro"><div><div className="eyebrow"><span className="tiny-square"/>SMART SENSORS / {current?.group||'INTELLIGENCE WORKSPACE'}</div><h1>{current?.name||'Page not found'}<span className="title-period">.</span></h1><p>{({ '/':'Your air quality operations, in perspective.','/thermal':'Physical DHT11 measurements and independent hardware estimates.','/monitoring':'Historical signals. Physical context. Transparent sensor states.','/explorer':'Inspect the evidence behind every estimate.','/predictions':'From independent sensor signals to a trusted concentration estimate.','/comparison':'Evaluate model performance on a common scientific basis.','/intelligence':'Understand reliability before drawing conclusions.','/connectivity':'The bridge between the field and your intelligence platform.','/system':'The complete provenance of your research workspace.'} as Record<string,string>)[location.pathname]}</p></div>{location.pathname!=='/thermal'&&<div className="intro-context"><span className="mono">{date(dataset.end)}</span><span>Latest source observation Ã‚Â· source-local time</span></div>}</div>
      {location.pathname!=='/thermal'&&<><div className="filter-bar"><div className="filter-field"><label htmlFor="source">DATA SOURCE</label><select id="source" value={dataset.source} onChange={e=>setTask(catalog.datasets.find(d=>d.source===e.target.value)!.id)}>{Array.from(new Set(catalog.datasets.map(d=>d.source))).map(source=><option key={source}>{source}</option>)}</select></div><div className="filter-field"><label htmlFor="pollutant">POLLUTANT</label><select id="pollutant" value={task.startsWith('co2')?'co2':task} onChange={e=>setTask(e.target.value as TaskId)}>{catalog.datasets.filter(d=>d.id!=='co2_esp32').map(d=><option key={d.id} value={d.id}>{d.label} Ã‚Â· {d.unit}</option>)}</select></div><div className="filter-field model-filter"><label htmlFor="model-family">MODEL FAMILY</label><select id="model-family" value={modelId} onChange={e=>setModelId(e.target.value as ModelId)}>{catalog.models.map(m=><option value={m.id} key={m.id}>{m.label}</option>)}</select></div><div className="filter-field station-filter"><label htmlFor="station">STATION</label><select id="station" value={station} disabled={!dataset.stations.length} onChange={e=>setStation(e.target.value)}>{dataset.stations.length?dataset.stations.map(s=><option key={s}>{s}</option>):<option value="">{task.startsWith('co2')?'Single room / Bolzano':'Single source / UCI'}</option>}</select></div><div className="filter-field"><label htmlFor="range">TIME RANGE</label><select id="range" value={range} onChange={e=>{if(e.target.value==='custom'){setStart(dataset.start.slice(0,16));setEnd(dataset.end.slice(0,16));}setRange(e.target.value);}}><option value="24h">Last 24 source hours</option><option value="7d">Last 7 source days</option><option value="30d">Last 30 source days</option><option value="all">Full archive</option><option value="custom">Custom interval</option></select></div><button className="refresh-button" onClick={refresh} disabled={refreshing} aria-label="Refresh data"><RefreshCw size={16} className={refreshing?'spin':''}/><span>Refresh</span></button></div>
      {task.startsWith('co2')&&<div className="co2-profile-bar"><div><strong>COÃ¢â€šâ€š experimental configuration</strong><span>Hourly mean / ppm / 2024 source data / historical mode</span></div><select aria-label="CO2 experimental configuration" value={task} onChange={e=>setTask(e.target.value as TaskId)}><option value="co2">A / Full-feature</option><option value="co2_esp32">B / ESP32-compatible</option></select><p>{task==='co2'?'Temperature, humidity, noise and pressure; causal input histories.':'Temperature and humidity only, with causal histories and timestamp features. Field accuracy with DHT11 is unvalidated.'}</p></div>}
      {range==='custom'&&<div className="custom-dates"><label>From<input type="datetime-local" value={start.slice(0,16)} min={dataset.start.slice(0,16)} max={end.slice(0,16)} onChange={e=>setStart(e.target.value)}/></label><label>Through<input type="datetime-local" value={end.slice(0,16)} min={start.slice(0,16)} max={dataset.end.slice(0,16)} onChange={e=>setEnd(e.target.value)}/></label><span>Source-local hourly timestamps, inclusive endpoints</span></div>}
      </>}<div className="page-content" key={location.pathname}><Routes><Route path="/" element={<CommandCenter/>}/><Route path="/monitoring" element={<Monitoring/>}/><Route path="/thermal" element={<ThermalMonitoring/>}/><Route path="/explorer" element={<Explorer/>}/><Route path="/predictions" element={<PredictionLab/>}/><Route path="/comparison" element={<Comparison/>}/><Route path="/intelligence" element={<Intelligence/>}/>{hardwareAllowed&&<Route path="/connectivity" element={<Connectivity/>}/>} <Route path="/system" element={<SystemInfo/>}/><Route path="*" element={<div className="panel"><h2>Page not found</h2><NavLink to="/">Open Command Center</NavLink></div>}/></Routes></div>
      <footer><span><Activity size={13}/>SMART SENSORS <span className="footer-divider">/</span> Monitor. Predict. Supervise.</span><span>Research environment <span className="footer-divider">Ã‚Â·</span> {hardwareAllowed?'Historical gas datasets / thermal live is opt-in':'Recorded datasets and experimental results'}</span></footer></main>
    </div></div></Context.Provider>;
}
export function PageGrid({children}:{children:ReactNode}){return <div className="bento-grid">{children}</div>;}
export function RunPicker(){const w=useWorkspace();const runs=w.catalog.runs.filter(r=>r.dataset_id===w.task&&r.model_id===w.modelId&&!r.smoke&&r.status==='COMPLETED');return <select aria-label="Saved model run" value={w.runId} onChange={e=>w.setRunId(e.target.value)} disabled={!runs.length}>{runs.length?runs.map(r=><option value={r.run_id} key={r.run_id}>{r.model_id.toUpperCase()} Ã‚Â· {r.run_id.slice(0,15)}</option>):<option>No local trained run</option>}</select>;}
export function PartitionPicker(){const w=useWorkspace();return <select aria-label="Evaluation split" value={w.partition} onChange={e=>w.setPartition(e.target.value)}><option value="test">Test split</option><option value="validation">Validation split</option><option value="train">Training split</option></select>;}
export function ExportData({label='Export CSV'}:{label?:string}){const w=useWorkspace();return <a className="button secondary" href={`/api/export?${w.query}`} download><Download size={14}/>{label}</a>;}
export function CapabilityNote({children}:{children:ReactNode}){return <div className="capability-note"><Cpu size={16}/><span>{children}</span></div>;}
