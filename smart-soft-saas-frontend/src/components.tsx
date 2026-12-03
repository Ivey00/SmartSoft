import { useEffect, useRef, type ReactNode } from 'react';
import * as echarts from 'echarts/core';
import { LineChart, BarChart, ScatterChart, HeatmapChart } from 'echarts/charts';
import { GridComponent, TooltipComponent, LegendComponent, DataZoomComponent, ToolboxComponent, VisualMapComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption } from 'echarts/core';
import { AlertCircle, Inbox, LoaderCircle } from 'lucide-react';
import type { Row } from './contracts';
echarts.use([LineChart, BarChart, ScatterChart, HeatmapChart, GridComponent, TooltipComponent, LegendComponent, DataZoomComponent, ToolboxComponent, VisualMapComponent, CanvasRenderer]);
export const colors = { cyan:'#35c9e8', blue:'#568efa', green:'#26c99a', violet:'#a78bfa', amber:'#f5b942', red:'#ef5964', text:'#8d9ba8', grid:'#23303b' };
export const fmt = (value: unknown, digits=2): string => typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('en-GB',{maximumFractionDigits:digits}) : '—';
export const date = (value: unknown, withTime=true): string => typeof value === 'string' ? value.replace('T',' ').slice(0,withTime?16:10) : '—';
export function Badge({children, tone='neutral'}:{children:ReactNode;tone?:string}) { return <span className={`badge ${tone}`}>{children}</span>; }
export function Panel({ title, eyebrow, action, children, className='' }:{title:string;eyebrow?:string;action?:ReactNode;children:ReactNode;className?:string}) { return <section className={`panel ${className}`}><div className="panel-heading"><div>{eyebrow&&<div className="eyebrow">{eyebrow}</div>}<h2>{title}</h2></div>{action}</div>{children}</section>; }
export function Empty({ title, children }:{title:string;children:ReactNode}) { return <div className="empty"><Inbox size={26}/><h3>{title}</h3><p>{children}</p></div>; }
export function Loading({label='Loading scientific data…'}:{label?:string}) { return <div className="loading" role="status"><LoaderCircle className="spin" size={19}/>{label}<div className="skeleton"/><div className="skeleton short"/></div>; }
export function ErrorState({error,retry}:{error:Error;retry:()=>void}) { return <div className="error-state" role="alert"><AlertCircle size={20}/><div><strong>Data could not be loaded</strong><p>{error.message}</p><button onClick={retry}>Try again</button></div></div>; }
export function Chart({option,height=300,label}:{option:EChartsCoreOption;height?:number;label:string}) {
  const ref=useRef<HTMLDivElement>(null); const chart=useRef<echarts.EChartsType | null>(null);
  useEffect(()=>{ if(!ref.current)return; const instance=echarts.init(ref.current,undefined,{renderer:'canvas'}); chart.current=instance; const observer=new ResizeObserver(()=>instance.resize()); observer.observe(ref.current); return()=>{observer.disconnect();instance.dispose();chart.current=null;}; },[]);
  useEffect(()=>{ const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches; chart.current?.setOption({ backgroundColor:'transparent', color:[colors.cyan,colors.violet,colors.blue,colors.amber], textStyle:{fontFamily:'Inter, Segoe UI, sans-serif',color:colors.text,fontSize:12}, animation:!reduced, animationDuration:400, animationDurationUpdate:220, ...option },true); },[option]);
  return <div ref={ref} className="scientific-chart" style={{height}} role="img" aria-label={label}/>;
}
export function timeOption(rows:Row[], series:{key:string;name:string;color:string;dashed?:boolean}[],unit:string,zoom=true): EChartsCoreOption {
  return { tooltip:{trigger:'axis',backgroundColor:'#17222d',borderColor:'#34434f',textStyle:{color:'#e8eef3'},valueFormatter:(v:unknown)=>`${fmt(v,3)} ${unit}`}, legend:{top:0,right:12,textStyle:{color:colors.text},itemWidth:15,itemHeight:3},
    grid:{left:66,right:22,top:48,bottom:zoom?64:34},
    xAxis:{type:'time',axisLine:{lineStyle:{color:colors.grid}},splitLine:{show:false},axisLabel:{color:colors.text,hideOverlap:true}},
    yAxis:{type:'value',name:unit,nameTextStyle:{color:colors.text,align:'right'},splitLine:{lineStyle:{color:colors.grid,type:'dashed'}},axisLabel:{color:colors.text}},
    dataZoom:zoom?[{type:'inside',filterMode:'none'},{type:'slider',height:14,bottom:9,borderColor:colors.grid,fillerColor:'#35c9e818',handleStyle:{color:colors.cyan},textStyle:{color:colors.text}}]:[],
    toolbox:{right:4,top:22,iconStyle:{borderColor:colors.text},feature:{saveAsImage:{title:'Save chart',name:'smart-sensors-chart',pixelRatio:2},dataZoom:{title:{zoom:'Select range',back:'Reset zoom'}},restore:{title:'Reset'}}},
    series:series.map(s=>({name:s.name,type:'line',showSymbol:false,connectNulls:false,smooth:false,lineStyle:{width:s.dashed?1.6:1.8,color:s.color,type:s.dashed?'dashed':'solid'},itemStyle:{color:s.color},data:rows.map(r=>[r.timestamp,r[s.key]])})) };
}
export function Bars({labels,values,name,color=colors.cyan,height=260,unit=''}:{labels:string[];values:(number|null)[];name:string;color?:string;height?:number;unit?:string}) { return <Chart label={name} height={height} option={{tooltip:{trigger:'axis',axisPointer:{type:'shadow'},valueFormatter:(v:unknown)=>`${fmt(v)} ${unit}`},grid:{left:120,right:35,top:12,bottom:28},xAxis:{type:'value',name:unit,splitLine:{lineStyle:{color:colors.grid}},axisLabel:{color:colors.text}},yAxis:{type:'category',data:labels,axisLabel:{color:colors.text,fontSize:11},axisTick:{show:false},axisLine:{show:false},inverse:true},series:[{type:'bar',name,data:values,barMaxWidth:13,itemStyle:{color,borderRadius:[0,2,2,0]}}]}}/>; }
export function DataTable({rows,columns}:{rows:Row[];columns:string[]}) { return <div className="table-scroll"><table><thead><tr>{columns.map(c=><th key={c}>{c}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{columns.map(c=><td key={c} className={r[c]===null?'missing-cell':''}>{r[c]===null?'Missing':typeof r[c]==='number'?fmt(r[c],3):String(r[c]??'—')}</td>)}</tr>)}</tbody></table></div>; }
export function JsonDetails({title,value}:{title:string;value:unknown}) { return <details className="json-details"><summary>{title}</summary><pre>{JSON.stringify(value,null,2)}</pre></details>; }
