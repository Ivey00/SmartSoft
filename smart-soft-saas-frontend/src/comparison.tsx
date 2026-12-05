import { useState } from 'react';
import { Cpu, Download } from 'lucide-react';
import { PageGrid, PartitionPicker, RunPicker, usePredictions, useWorkspace } from './App';
import { useApi } from './api';
import { Badge, Bars, Chart, Empty, ErrorState, JsonDetails, Loading, Panel, colors, fmt, timeOption } from './components';
import type { ComparisonData, ModelId } from './contracts';
import { modelColors, modelLabel, preferredRun } from './modelUi';
import { ModelAvailability, Co2ExperimentSummary } from './modelPanels';

export default function ComparisonPage(){
  const w=useWorkspace();const detail=usePredictions();
  const [rank,setRank]=useState('rmse');const [view,setView]=useState('residual');
  const [choices,setChoices]=useState<Record<string,string>>({});
  function chooseRun(modelId:ModelId,runId:string){
    setChoices(previous=>({...previous,[`${w.task}:${w.partition}:${modelId}`]:runId}));
    w.setModelId(modelId);w.setRunId(runId);
  }
  const candidates=w.catalog.models.flatMap(m=>{
    const choice=choices[`${w.task}:${w.partition}:${m.id}`];
    const explicit=w.catalog.runs.find(r=>r.run_id===choice&&r.dataset_id===w.task&&r.model_id===m.id&&!r.smoke&&r.status==='COMPLETED');
    const run=explicit||(m.id===w.modelId&&w.run?.metrics[w.partition]?w.run:preferredRun(w.catalog.runs,m.id,w.task,w.partition));
    return run?.metrics[w.partition]?[run]:[];
  });
  const reference=(w.run?.metrics[w.partition]?w.run:undefined)||candidates[0];
  const group=reference?.comparison_groups[w.partition];
  const aligned=candidates.filter(r=>!!group&&r.comparison_groups[w.partition]===group);
  const comparison=useApi<ComparisonData>(aligned.length?`comparison?${w.query}&partition=${w.partition}&runs=${aligned.map(r=>r.run_id).join(',')}`:null);
  const ranked=[...aligned].sort((a,b)=>{
    const x=a.metrics[w.partition].metrics[rank],y=b.metrics[w.partition].metrics[rank];
    return x==null?1:y==null?-1:rank==='r2'?y-x:x-y;
  });
  const selected=w.run?.metrics[w.partition];
  const rows=detail.data?.predictions||[];
  const histogram=detail.data?.residual_histogram;
  const diagnosticOption=view==='residual'?timeOption(rows,[{key:'residual',name:'Actual − predicted',color:colors.amber}],w.dataset.unit):view==='scatter'?{
    tooltip:{trigger:'item',formatter:(p:{data:number[]})=>`Actual ${fmt(p.data[0],3)} / predicted ${fmt(p.data[1],3)} ${w.dataset.unit}`},
    grid:{left:65,right:25,bottom:55,top:25},
    xAxis:{type:'value',name:`Actual (${w.dataset.unit})`,nameLocation:'middle',nameGap:30,splitLine:{lineStyle:{color:colors.grid}}},
    yAxis:{type:'value',name:`Predicted (${w.dataset.unit})`,splitLine:{lineStyle:{color:colors.grid}}},
    series:[{type:'scatter',symbolSize:4,itemStyle:{color:modelColors[w.modelId],opacity:.6},data:detail.data?.scatter||[]}]
  }:{
    tooltip:{trigger:'axis'},grid:{left:65,right:25,top:25,bottom:65},
    xAxis:{type:'category',name:w.dataset.unit,data:histogram?.counts.map((_,i)=>fmt((histogram.edges[i]+histogram.edges[i+1])/2,2)),axisLabel:{rotate:30}},
    yAxis:{type:'value',name:'Observations',splitLine:{lineStyle:{color:colors.grid}}},
    series:[{type:'bar',data:histogram?.counts,itemStyle:{color:colors.amber}}]
  };
  return <>
    <ModelAvailability/>
    <Co2ExperimentSummary/>
    <div className="section-toolbar"><div className="inline-controls"><RunPicker/><PartitionPicker/></div><Badge tone="violet">Within-task comparison · {w.dataset.label}</Badge></div>
    <Panel title="Four-model benchmark registry" eyebrow={`${w.dataset.source} / ${w.dataset.label} / ${w.partition.toUpperCase()}`} action={<label className="compact-label">Rank by<select aria-label="Rank metric" value={rank} onChange={e=>setRank(e.target.value)}><option value="rmse">RMSE · lower better</option><option value="mae">MAE · lower better</option><option value="r2">R² · higher better</option></select></label>}>
      <div className="table-scroll"><table className="benchmark-table"><thead><tr><th>Model / selected run</th><th>Evaluation status</th><th>MAE ({w.dataset.unit})</th><th>MSE ({w.dataset.unit})²</th><th>RMSE ({w.dataset.unit})</th><th>R²</th><th>Rank</th></tr></thead><tbody>{w.catalog.models.map(model=>{
        const run=candidates.find(r=>r.model_id===model.id);
        const metric=run?.metrics[w.partition].metrics;
        const local=w.catalog.runs.filter(r=>r.model_id===model.id&&r.dataset_id===w.task&&!r.smoke&&r.status==='COMPLETED');
        return <tr key={model.id} className={w.modelId===model.id?'selected-model-row':''}>
          <td><button className="model-select-button" disabled={!local.length} onClick={()=>chooseRun(model.id,run?.run_id||local[0].run_id)} aria-label={`Inspect ${model.label} evaluation`}><span className="table-model"><Cpu size={15} style={{color:modelColors[model.id]}}/>{model.label}</span></button><select aria-label={`${model.label} comparison run`} value={run?.run_id||choices[`${w.task}:${w.partition}:${model.id}`]||''} disabled={!local.length} onChange={e=>chooseRun(model.id,e.target.value)}>{!local.length?<option value="">Local artifacts missing</option>:local.map(r=><option key={r.run_id} value={r.run_id}>{r.run_id}{r.metrics[w.partition]?'':' · no split metrics'}</option>)}</select></td>
          <td><Badge tone={run?'green':'neutral'}>{run?'Saved evaluation':local.length?'Split not evaluated':model.implementation_available?'Code ready · no local results':'Implementation missing'}</Badge></td>
          {['mae','mse','rmse','r2'].map(k=><td key={k} className="mono">{fmt(metric?.[k],3)}</td>)}
          <td>{run&&ranked.includes(run)&&run.metrics[w.partition].metrics[rank]!=null?`#${ranked.indexOf(run)+1}`:'—'}</td>
        </tr>;
      })}</tbody></table></div>
      <p className="micro-note">Ranking requires identical pollutant, units, split, ordered features, window, preprocessing, sample hash and target hash. {aligned.length<2?'Fewer than two comparable model evaluations are installed; comparative superiority cannot be established.':''} All metrics are saved full-split values, independent of chart date/station filters. Models with different cohorts are not ranked together.</p>
    </Panel>
    <PageGrid>
      <Panel className="span-8" title="Aligned models · actual versus predicted" eyebrow={reference?`REFERENCE COHORT / ${modelLabel(reference.model_id)}`:'NO COMPARABLE COHORT'}>
        {comparison.isFetching&&!comparison.data?<Loading/>:comparison.error?<ErrorState error={comparison.error} retry={()=>comparison.refetch()}/>:comparison.data?.series.length?<><Chart height={350} label="Aligned model predictions and actual measurements" option={timeOption(comparison.data.series,[{key:'actual',name:'Measured',color:colors.cyan},...aligned.map(r=>({key:r.model_id,name:modelLabel(r.model_id),color:modelColors[r.model_id],dashed:true}))],w.dataset.unit)}/><p className="micro-note">{fmt(comparison.data.samples,0)} accepted windows in this station/interval. Exact row identities and actual targets are checked again before overlay. Missing hours remain gaps.</p></>:<Empty title="No aligned evaluation signal">Install the saved results or adjust your date/station selection.</Empty>}
      </Panel>
      <Panel className="span-4" title={`${rank.toUpperCase()} · comparable cohort`}><Bars labels={ranked.map(r=>modelLabel(r.model_id))} values={ranked.map(r=>r.metrics[w.partition].metrics[rank])} name={rank.toUpperCase()} color={colors.violet} unit={rank==='r2'?'':w.dataset.unit}/><p className="micro-note">Never rank raw errors across pollutants or combine validation and test scores.</p></Panel>
      <Panel className="span-8" title={`${w.model.label} · prediction diagnostics`} action={<div className="segmented">{[['residual','Residuals'],['scatter','Scatter'],['histogram','Distribution']].map(([id,label])=><button className={view===id?'active':''} key={id} onClick={()=>setView(id)}>{label}</button>)}</div>}>
        {detail.isFetching&&!detail.data?<Loading/>:detail.error?<ErrorState error={detail.error} retry={()=>detail.refetch()}/>:rows.length?<Chart height={310} label={view==='residual'?'Residual over time, actual minus predicted':view==='scatter'?'Predicted versus actual scatter':'Residual distribution from all filtered prediction pairs'} option={diagnosticOption}/>:<Empty title="No diagnostics for the selected model">Choose a saved model run with predictions in this interval and split.</Empty>}
        <p className="micro-note">Residual = actual − predicted; positive values indicate underprediction. The histogram uses all filtered finite pairs. Scatter uses at most 1,800 original pairs; time series alone may be aggregated for display.</p>
      </Panel>
      <Panel className="span-4" title="Selected model provenance"><div className="model-facts"><span>Model<b>{w.model.label}</b></span><span>Accepted windows<b className="mono">{fmt(selected?.total_samples,0)}</b></span><span>Finite pairs<b className="mono">{fmt(selected?.valid_pairs,0)}</b></span><span>NRMSE denominator<b className="mono">{fmt(selected?.normalization?.denominator,3)}</b></span><span>Acceptance<Badge>Not configured</Badge></span></div><p className="micro-note">NRMSE divides RMSE by the recorded target range; it is not a percentage. Final test scores must not guide tuning.</p>{w.run?.artifact_paths.predictions&&<a className="button secondary full-width" href={`/api/artifact/${w.runId}/predictions`} download><Download size={14}/>Full prediction CSV</a>}<JsonDetails title="Saved full-split metric record" value={selected||'Unavailable'}/></Panel>
    </PageGrid>
  </>;
}
