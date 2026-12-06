import { test, expect } from '@playwright/test';

// Keep local scientific UI regressions independent of optional internet fonts.
test.beforeEach(async({page})=>{
  await page.route('https://fonts.googleapis.com/**', route=>route.fulfill({contentType:'text/css',body:''}));
});

test('real-data command center, navigation and responsive layout', async ({page}) => {
  const errors:string[]=[]; page.on('pageerror',e=>errors.push(e.message));
  page.on('console',message=>{if(message.type()==='error')errors.push(message.text());});
  await page.goto('/');
  await expect(page.getByRole('heading',{name:'Command Center.'})).toBeVisible();
  await expect(page.getByRole('button',{name:/CO Recorded/})).toBeVisible();
  await expect(page.locator('.pollutant-card')).toHaveCount(5);
  await expect(page.getByRole('img',{name:'Actual and predicted CO in mg/m³'})).toBeVisible();
  await page.screenshot({path:'test-results/command-center-desktop.png',fullPage:true});
  for(const [path,title] of [['/monitoring','Sensor Monitoring.'],['/explorer','Data Explorer.'],['/predictions','Prediction Lab.'],['/comparison','Model Comparison.'],['/intelligence','Sensor Intelligence.'],['/connectivity','Edge & Connectivity.'],['/system','System Information.']]){
    await page.locator(`nav a[href="${path}"]`).click();
    await expect(page.getByRole('heading',{name:title,exact:true})).toBeVisible();
  }
  await page.goto('/');
  await page.setViewportSize({width:390,height:844});
  await expect(page.getByRole('heading',{name:'Command Center.'})).toBeVisible();
  await expect(page.getByRole('img',{name:'Actual and predicted CO in mg/m³'})).toBeVisible();
  await page.screenshot({path:'test-results/command-center-mobile.png',fullPage:true});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBeTruthy();
  await page.getByRole('button',{name:'Open navigation'}).click();
  await page.locator('nav a[href="/connectivity"]').click();
  await expect(page.getByText('No devices registered',{exact:true})).toBeVisible();
  expect(errors).toEqual([]);
});

test('station filters, real source table and meaningful empty state', async({page})=>{
  await page.goto('/explorer');
  await expect(page.getByRole('heading',{name:'Data Explorer.'})).toBeVisible();
  await page.locator('#pollutant').selectOption('so2');
  await expect(page.locator('#station')).toBeEnabled();
  await page.locator('#station').selectOption('Dongsi');
  await expect(page.locator('tbody tr').first()).toContainText('Dongsi');
  await page.getByRole('button',{name:'Next page'}).click();
  await expect(page.locator('.pagination')).toContainText('Rows 26');
  await page.getByRole('tab',{name:'Missing values'}).click();
  await expect(page.getByRole('img',{name:'Missing values'})).toBeVisible();
  await page.locator('nav a[href="/predictions"]').click();
  await page.getByLabel('Evaluation split').selectOption('train');
  await expect(page.getByText('No predictions in this interval',{exact:true})).toBeVisible();
});

test('historical inference executes real saved LSTM and is labeled',async({page})=>{
  await page.goto('/predictions');
  await expect(page.getByRole('button',{name:'Run historical inference'})).toBeEnabled();
  await page.getByRole('button',{name:'Run historical inference'}).click();
  await expect(page.getByText('VALID',{exact:true})).toBeVisible({timeout:85000});
  await expect(page.getByText('Model output · never a physical reading',{exact:true})).toBeVisible();
  await expect(page.getByRole('button',{name:'Export result'})).toBeVisible();
});

test('all team models are selectable and missing weights are never presented as missing code',async({page})=>{
  const errors:string[]=[];page.on('pageerror',error=>errors.push(error.message));
  page.on('console',message=>{if(message.type()==='error')errors.push(message.text());});
  await page.goto('/predictions');
  await expect(page.locator('#model-family')).toBeVisible();
  await expect(page.locator('#model-family option')).toHaveCount(4);
  const catalog=await (await page.request.get('/api/catalog')).json();
  for(const model of catalog.models){
    await page.locator('#model-family').selectOption(model.id);
    if(!model.inference_tasks.includes('co')){
      await expect(page.getByRole('button',{name:'Run historical inference'})).toBeDisabled();
      await expect(page.getByText(`${model.label} · local results not installed for CO`,{exact:true})).toBeVisible();
    }
  }
  await page.locator('#model-family').selectOption('linear');
  await page.locator('nav a[href="/system"]').click();
  await expect(page.getByText('LinearSensor',{exact:true})).toBeVisible();
  await expect(page.getByText('Ordinary least squares has no per-epoch loss curve.',{exact:false})).toBeVisible();
  await page.locator('nav a[href="/comparison"]').click();
  await expect(page.getByRole('heading',{name:'Four-model benchmark registry'})).toBeVisible();
  await expect(page.locator('.benchmark-table tbody tr')).toHaveCount(4);
  await expect(page.getByRole('img',{name:'Aligned model predictions and actual measurements'})).toBeVisible();
  await page.getByRole('button',{name:'Inspect LSTM evaluation'}).click();
  await expect(page.locator('#model-family')).toHaveValue('lstm');
  await page.getByRole('button',{name:'Distribution',exact:true}).click();
  await expect(page.getByRole('img',{name:'Residual distribution from all filtered prediction pairs'})).toBeVisible();
  expect(errors).toEqual([]);
});
