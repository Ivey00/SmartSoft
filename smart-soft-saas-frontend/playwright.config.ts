import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: './tests', timeout: 90000, workers: 1,
  expect: { timeout: 30000 },
  use: { baseURL: process.env.SMARTSOFT_BASE_URL || 'http://127.0.0.1:8765', channel:'msedge', headless:true, viewport:{width:1440,height:1000}, screenshot:'only-on-failure' },
  reporter: 'list'
});
