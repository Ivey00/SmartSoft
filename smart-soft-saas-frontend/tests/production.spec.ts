import {test,expect} from '@playwright/test';

test('cloud interface retains recorded results and never requests physical devices',async({page,request})=>{
 test.skip(process.env.SMARTSOFT_TEST_MODE!=='production','Requires the production Docker image');
 const calls:string[]=[];const errors:string[]=[];
 page.on('request',r=>calls.push(r.url()));page.on('pageerror',e=>errors.push(e.message));
 await page.route('https://fonts.googleapis.com/**',r=>r.fulfill({contentType:'text/css',body:''}));
 const catalog=await (await request.get('/api/catalog')).json();
 expect(catalog.capabilities.local_hardware).toBe(false);expect(catalog.runs).toHaveLength(24);
 await page.goto('/thermal');
 await expect(page.getByRole('heading',{name:'DHT11 thermal soft sensor'})).toBeVisible();
 await expect(page.getByRole('img',{name:'Thermal physical versus estimated temperature'})).toBeVisible();
 await expect(page.locator('nav a[href="/connectivity"]')).toHaveCount(0);
 await expect(page.getByLabel('Thermal data source')).toHaveCount(0);
 await expect(page.getByRole('button',{name:/live inference/i})).toHaveCount(0);
 await expect(page.getByText('Connectivity & freshness',{exact:true})).toHaveCount(0);
 await expect(page.getByText('Recorded experimental features',{exact:true})).toBeVisible();
 for(const model of ['linear','mlp','cnn','lstm']){
  await page.getByLabel('Thermal model',{exact:true}).selectOption(model);
  await expect(page.getByRole('img',{name:'Thermal physical versus estimated temperature'})).toBeVisible();
 }
 await page.getByLabel('Thermal fault scenario').selectOption('missing');
 await expect(page.getByText('SIMULATED FAULT',{exact:false}).first()).toBeVisible();
 await page.screenshot({path:'test-results/production-thermal.png',fullPage:true});
 for(const [path,title] of [['/','Command Center.'],['/explorer','Data Explorer.'],['/comparison','Model Comparison.'],['/intelligence','Sensor Intelligence.'],['/predictions','Prediction Lab.']]){
  await page.goto(path);await expect(page.getByRole('heading',{name:title,exact:true})).toBeVisible();
 }
 await expect(page.getByRole('button',{name:'Run historical inference'})).toBeEnabled();
 await page.getByRole('button',{name:'Run historical inference'}).click();
 await expect(page.getByText('VALID',{exact:true})).toBeVisible();
 await page.waitForTimeout(2500);
 expect(calls.filter(url=>/\/api\/thermal\/(live|control)|localhost:8085|:1883/.test(url))).toEqual([]);
 for(const path of ['/connectivity','/api/thermal/live'])expect((await request.get(path)).status()).toBe(404);
 expect((await request.post('/api/thermal/control',{data:{action:'start'}})).status()).toBe(404);
 expect(errors).toEqual([]);
});
