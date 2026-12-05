import type { ModelId, ModelRun } from './contracts';
export const modelLabel = (id:string) => ({linear:'Linear Regression',cnn:'CNN',lstm:'LSTM',mlp:'MLP'}[id]||id.toUpperCase());
export const modelColors:Record<string,string> = {linear:'#f5b942',cnn:'#568efa',lstm:'#a78bfa',mlp:'#26c99a'};
export function preferredRun(runs:ModelRun[],modelId:string,task:string,partition:string) {
  const available = runs.filter(r=>r.model_id===modelId&&r.dataset_id===task&&!r.smoke&&r.status==='COMPLETED');
  return [...available].sort((a,b)=>Number(!!b.metrics[partition])-Number(!!a.metrics[partition]) || Number(b.inference_available)-Number(a.inference_available) || b.created_at.localeCompare(a.created_at))[0];
}
export function faultArtifact(run:ModelRun|undefined,fault:string) {
  if(!run)return undefined;
  // Each team registered different keys. Resolve by the registered relative
  // artifact and extension rather than assuming LSTM-specific key names.
  return Object.entries(run.artifact_paths).find(([key,path])=>path.toLowerCase().endsWith('.png')&&new RegExp(`(^|[/_])${fault}([/_.]|$)`,'i').test(`${key}/${path}`))?.[0];
}
export function faultReport(run:ModelRun|undefined) {
  return run&&Object.entries(run.artifact_paths).find(([key,path])=>path.endsWith('.json')&&/supervision|fault_experiments/.test(`${key}/${path}`))?.[0];
}
