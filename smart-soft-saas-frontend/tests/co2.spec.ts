import {test,expect} from '@playwright/test';

test('fifth pollutant and both genuine CO2 experimental profiles',async({page,request})=>{
  test.setTimeout(180000);
  const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));
  const catalog=await (await request.get('/api/catalog')).json();
  expect(new Set(catalog.datasets.map((d:{pollutant_id:string})=>d.pollutant_id)).size).toBe(5);
  await page.goto('/');
  await expect(page.locator('.pollutant-card')).toHaveCount(5);
  await page.locator('#pollutant').selectOption('co2');
  await expect(page.getByLabel('CO2 experimental configuration')).toBeVisible();
  await expect(page.locator('#source')).toHaveValue('Bolzano HomeCoach');
  await page.locator('nav a[href="/predictions"]').click();
  // Fixed archived endpoint known to have complete hourly raw input coverage.
  const proof=await (await request.get('/api/runs/'+catalog.runs.find((r:{dataset_id:string;model_id:string})=>r.dataset_id==='co2'&&r.model_id==='lstm').run_id+'?partition=validation')).json();
  const endpoint=proof.predictions.find((r:{actual:number|null;predicted:number|null})=>r.actual!==null&&r.predicted!==null)?.timestamp;
  for(const profile of ['co2','co2_esp32']){
    await page.getByLabel('CO2 experimental configuration').selectOption(profile);
    for(const family of ['linear','cnn','lstm','mlp']){
      await page.locator('#model-family').selectOption(family);
      await expect(page.getByRole('button',{name:'Run historical inference'})).toBeEnabled();
      await expect(page.locator('.model-availability')).toHaveCount(0);
      await expect(page.getByRole('img',{name:'Actual and predicted CO₂ in ppm'})).toBeVisible();
    }
    if(profile==='co2'){
      await page.getByLabel('Inference endpoint').fill('2024-12-20T12:00');
      const inference=page.waitForResponse(r=>r.url().endsWith('/api/inference')&&r.request().method()==='POST',{timeout:85000});
      await page.getByRole('button',{name:'Run historical inference'}).click();
      expect((await inference).ok()).toBeTruthy();
      await expect(page.getByText('UNAVAILABLE',{exact:true})).toBeVisible();
    }
    // Earliest saved validation endpoint with complete inputs; shared by A/B.
    await page.getByLabel('Inference endpoint').fill(endpoint.slice(0,16));
    await page.getByRole('button',{name:'Run historical inference'}).click();
    await expect(page.getByText('VALID',{exact:true})).toBeVisible();
    await page.locator('nav a[href="/comparison"]').click();
    await expect(page.getByRole('img',{name:'Aligned model predictions and actual measurements'})).toBeVisible();
    await page.locator('nav a[href="/predictions"]').click();
  }
  await page.locator('nav a[href="/explorer"]').click();
  await expect(page.locator('thead')).toContainText('CO2');
  await expect(page.locator('thead')).not.toContainText('Pressure');
  await expect(page.locator('thead')).not.toContainText('Noise');
  await page.locator('nav a[href="/connectivity"]').click();
  await expect(page.getByText('No devices registered',{exact:true})).toBeVisible();
  await page.setViewportSize({width:390,height:844});
  await page.screenshot({path:'test-results/co2-mobile.png',fullPage:true});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBeTruthy();
  expect(errors).toEqual([]);
});
