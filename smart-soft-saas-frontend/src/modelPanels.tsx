import { Link } from 'react-router-dom';
import { FileCheck2, FolderOpen, Info } from 'lucide-react';
import { useWorkspace } from './App';
import { useApi } from './api';
import type { ModelInformation } from './contracts';
import { Badge, JsonDetails, Panel, fmt } from './components';
import { modelLabel } from './modelUi';

export function Co2ExperimentSummary(){
  const w=useWorkspace();
  const profiles=w.catalog.co2_summary?.profiles;
  if(!w.task.startsWith('co2')||!profiles)return null;
  const baseline=profiles[w.task]?.baselines.metrics[w.partition];
  return <Panel title="CO₂ experimental comparison" eyebrow="BEST MODEL SELECTED BY VALIDATION RMSE / TEST REPORTED SEPARATELY">
    <div className="table-scroll"><table><thead><tr><th>Configuration</th><th>Validation-selected model</th><th>Validation RMSE (ppm)</th><th>Test RMSE (ppm)</th><th>Test R²</th></tr></thead><tbody>{Object.entries(profiles).map(([id,value])=><tr key={id}><td>{id==='co2'?'A / Full-feature':'B / ESP32-compatible'}</td><td>{modelLabel(value.selected_by_validation.model_id)}</td><td>{fmt(value.selected_by_validation.validation.metrics.rmse,3)}</td><td>{fmt(value.selected_by_validation.test.metrics.rmse,3)}</td><td>{fmt(value.selected_by_validation.test.metrics.r2,3)}</td></tr>)}</tbody></table></div>
    <div className="model-facts"><span>Training-mean reference · {w.partition}<b>{fmt(baseline?.training_target_mean.metrics.rmse,3)} ppm RMSE</b></span><span>Causal measured-CO₂ persistence · {w.partition}<b>{fmt(baseline?.causal_measured_persistence.metrics.rmse,3)} ppm RMSE</b></span></div>
    <p className="micro-note">Both profiles use identical target timestamps. Persistence requires a previous measured CO₂ value and is a reference only; target history never enters the soft sensors. Full-feature inputs do not guarantee better performance. DHT11 field accuracy and live MQTT ingestion remain unvalidated.</p>
  </Panel>;
}

export function ModelAvailability(){
  const w=useWorkspace();
  const information=useApi<ModelInformation>(`model-info?model=${w.modelId}`);
  if(w.run)return null;
  return <div className="model-availability" role="status">
    <div className="availability-heading"><FolderOpen size={20}/><div><strong>{w.model.label} · local results not installed for {w.dataset.label}</strong><p>{w.model.implementation_available?'The team’s inference code is integrated. Its original trained artifacts are needed to execute predictions and display verified evaluation results.':'The model inference implementation is not present in this checkout.'}</p></div><Badge tone="amber">Artifacts needed</Badge></div>
    <code>{information.data?.required_local_results||`${w.model.directory}/results/${w.task}/<run_id>/`}</code>
    <p>Copy the original results folder from the model author, including its manifest, checkpoint, fitted preprocessing and evaluation exports. Keep the relative paths, then use Refresh. No retraining is required.</p>
    <Link to="/system" className="text-link"><Info size={14}/>Inspect model contract and provisioning details</Link>
  </div>;
}

export function ModelDocumentation(){
  const w=useWorkspace();const information=useApi<ModelInformation>(`model-info?model=${w.modelId}`);
  const info=information.data;
  return <><div className="model-facts"><span>Model implementation<Badge tone={w.model.implementation_available?'green':'amber'}>{w.model.implementation_available?'Code available':'Missing'}</Badge></span><span>Inference class<b className="mono">{w.model.inference_class}</b></span><span>Model input layout<b className="mono">{w.model.input_layout}</b></span><span>Local evaluated tasks<b>{w.model.evaluated_tasks.map(t=>t.toUpperCase()).join(' · ')||'Artifacts not installed'}</b></span></div>
    {info&&<><JsonDetails title="Artifact provisioning contract" value={{results_directory:info.required_local_results,required:info.required_artifacts,provisioning:info.provisioning}}/>{info.readme&&<details className="json-details"><summary>Team model documentation · original README</summary><pre>{info.readme}</pre></details>}</>}
    {w.modelId==='linear'&&<p className="micro-note">Ordinary least squares has no per-epoch loss curve. Its fitted coefficients and numerical diagnostics are available only through the saved artifacts.</p>}
    {w.modelId==='mlp'&&w.task==='so2'&&<div className="capability-note">The MLP team marks SO₂ as diagnostic-only. The web bridge keeps fallback disabled and preserves negative raw estimates rather than clipping them.</div>}
  </>;
}
