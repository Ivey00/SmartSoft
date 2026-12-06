// Explicit: a local Vite build remains development-capable unless requested otherwise.
const variables=(import.meta as ImportMeta & {env:Record<string,string|undefined>}).env;
export const productionBuild=variables.VITE_SMARTSOFT_MODE==='production';
export function localHardwareAllowed(capabilities?:{local_hardware:boolean}){
  return !productionBuild && capabilities?.local_hardware!==false;
}
