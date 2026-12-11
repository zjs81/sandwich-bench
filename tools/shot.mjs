// Headless WebGPU screenshot helper: node tools/shot.mjs <out.png> [waitMs] [js-to-eval-before-wait]
import puppeteer from 'puppeteer-core';
const [out = 'shot.png', wait = '8000', pre = ''] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: '/usr/bin/google-chrome',
  headless: process.env.HEADED ? false : 'new',
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--enable-gpu', '--window-size=1600,1000'],
  userDataDir: process.env.PROFILE || undefined,
  defaultViewport: { width: 1600, height: 1000 },
});
const page = await browser.newPage();
page.on('console', (m) => console.log('[console]', m.type(), m.text().slice(0, 400)));
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
await page.goto('http://127.0.0.1:5199/', { waitUntil: 'load' });
await page.waitForFunction(() => window.__sim || document.getElementById('error'), { timeout: 120000 }).catch(() => {});
if (pre) console.log('[eval]', JSON.stringify(await page.evaluate(pre)));
const times = (process.env.SHOTS || wait).split(',').map(Number);
let t = 0;
for (const [i, at] of times.entries()) {
  await new Promise((r) => setTimeout(r, at - t));
  t = at;
  console.log('[status]', at, await page.evaluate(() => document.getElementById('status')?.textContent + ' | ' + (document.getElementById('error')?.textContent || '')));
  await page.screenshot({ path: times.length > 1 ? out.replace('.png', `-${i}.png`) : out });
}
await browser.close();
