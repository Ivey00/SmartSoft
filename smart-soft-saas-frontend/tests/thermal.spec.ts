import { test, expect } from '@playwright/test';
test('thermal real artifacts, replay, six labelled scenarios and live controls',async({page,request})=>{
 const summary=await (await request.get('/api/thermal/summary')).json();expect(summary.status).toBe('READY');expect(summary.models).toHaveLength(4);
 await page.goto('/thermal');await expect(page.getByRole('heading',{name:'DHT11 thermal soft sensor'})).toBeVisible();
 await expect(page.getByText('Four-model performance comparison',{exact:true})).toBeVisible();
 await expect(page.getByRole('img',{name:'Thermal physical versus estimated temperature'})).toBeVisible();
 await expect(page.getByLabel('Thermal data source')).toHaveValue('replay');
 for(const fault of summary.fault_types){
  await page.getByLabel('Thermal fault scenario').selectOption(fault);
  await expect(page.getByText('SIMULATED FAULT Â· COPY ONLY',{exact:true})).toBeVisible();
  const payload=await (await request.get('/api/thermal/replay?limit=200&fault='+fault)).json();
  expect(payload.simulated_fault).toBe(true);expect(payload.rows).toHaveLength(200);
 }
 await page.getByLabel('Thermal data source').selectOption('live');
 await expect(page.getByRole('button',{name:'Start live inference'})).toBeVisible();
 await expect(page.getByText('LIVE HARDWARE',{exact:true}).first()).toBeVisible();
 await page.getByRole('button',{name:'Stop live inference'}).click();
 await page.screenshot({path:'test-results/thermal-dashboard.png',fullPage:true});
 await page.getByRole('link',{name:'Prediction Lab',exact:true}).click();
 await expect(page.locator('#pollutant')).toBeVisible();
});


test('thermal model selector changes to Linear Regression and persists on reload',async({page,request})=>{
 const original=await (await request.get('/api/thermal/summary')).json();
 await page.goto('/thermal');
 await page.getByLabel('Thermal model',{exact:true}).selectOption('linear');
 await expect(page.getByText('Active model: Linear Regression',{exact:true})).toBeVisible();
 await page.reload();
 await expect(page.getByLabel('Thermal model',{exact:true})).toHaveValue('linear');
 await expect(page.getByText('Active model: Linear Regression',{exact:true})).toBeVisible();
 const result=await (await request.get('/api/thermal/replay?limit=180&model=linear')).json();
 expect(result.rows.every((r:{active_model:string})=>r.active_model==='linear')).toBeTruthy();
 const summary=await (await request.get('/api/thermal/summary')).json();
 expect(summary.recommended).toBe(original.recommended);
 await page.screenshot({path:'test-results/thermal-linear-regression.png',fullPage:true});
});
