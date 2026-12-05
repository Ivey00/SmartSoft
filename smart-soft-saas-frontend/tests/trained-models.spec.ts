import { test, expect } from '@playwright/test';

// Run explicitly after the campaign: this suite requires genuine local results.
test('real trained model artifacts reach the dashboard and native inference',async({page,request})=>{
  test.setTimeout(240000); // Sixteen real CSV-backed model/task selections.
  test.skip(!process.env.SMARTSOFT_VERIFY_MODELS,'Opt-in verification requires genuine local training artifacts.');
  const catalog=await (await request.get('/api/catalog')).json();
  const families=(process.env.SMARTSOFT_VERIFY_MODELS||'mlp,linear,cnn,lstm').split(',');
  const tasks=(process.env.SMARTSOFT_VERIFY_TASKS||'co,nox,so2,o3').split(',');
  for(const family of families){
    const model=catalog.models.find((m:{id:string})=>m.id===family);
    expect(model.implementation_available).toBeTruthy();
    for(const task of tasks){expect(model.inference_tasks).toContain(task);expect(model.evaluated_tasks).toContain(task);}
  }
  const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('/predictions');
  for(const family of families){
    await page.locator('#model-family').selectOption(family);
    for(const task of tasks){
      await page.locator('#pollutant').selectOption(task);
      await expect(page.getByRole('button',{name:'Run historical inference'})).toBeEnabled();
      await expect(page.locator('.model-availability')).toHaveCount(0);
      await expect(page.getByRole('img',{name:new RegExp('Actual and predicted')})).toBeVisible();
    }
  }
  // A fixed CO endpoint, not one selected using model accuracy.
  await page.locator('#pollutant').selectOption('co');
  await page.locator('#model-family').selectOption(families[0]);
  await page.getByRole('button',{name:'Run historical inference'}).click();
  await expect(page.getByText('VALID',{exact:true})).toBeVisible({timeout:85000});
  await page.locator('nav a[href="/comparison"]').click();
  await expect(page.getByRole('img',{name:'Aligned model predictions and actual measurements'})).toBeVisible();
  await page.screenshot({path:'test-results/trained-model-comparison.png',fullPage:true});
  expect(errors).toEqual([]);
});
