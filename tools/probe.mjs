import puppeteer from 'puppeteer-core';
const sets = {
  d: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-features=Vulkan', '--use-vulkan=native'],
  e: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU', '--use-angle=vulkan', '--enable-gpu'],
  f: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPU', '--use-angle=vulkan', '--enable-gpu'],
  g: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-features=Vulkan', '--ozone-platform=headless'],
};
for (const [k, args] of Object.entries(sets)) {
  const b = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: process.env.HEADED ? false : 'new', args });
  const p = await b.newPage();
  await p.goto('http://127.0.0.1:5199/textures/wood_diff.jpg');
  const r = await p.evaluate(async () => { try { const a = await navigator.gpu?.requestAdapter(); return a ? (a.info?.vendor + ' ' + a.info?.architecture) : 'no adapter'; } catch (e) { return 'err ' + e.message; } });
  console.log(k, r);
  await b.close();
}
