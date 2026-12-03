import { useQuery } from '@tanstack/react-query';
export function params(values: Record<string, string | number | undefined>) {
  const q = new URLSearchParams();
  Object.entries(values).forEach(([k,v]) => { if(v !== undefined && v !== '') q.set(k,String(v)); });
  return q.toString();
}
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`/api/${path}`, init);
  if (!r.ok) { const body = await r.json().catch(() => ({})); throw new Error(body.error || `Service returned ${r.status}`); }
  return r.json();
}
export function useApi<T>(path: string | null) {
  return useQuery<T, Error>({ queryKey: [path], queryFn: () => request<T>(path!), enabled: !!path, staleTime: 60_000, retry: 1 });
}
export function saveJson(value: unknown, filename: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value,null,2)], {type:'application/json'}));
  const a = document.createElement('a'); a.href=url; a.download=filename; a.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
}
