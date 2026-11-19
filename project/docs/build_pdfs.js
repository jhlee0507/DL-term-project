// Render the proposal to PDF with headless Chromium:  node build_pdfs.js
const { chromium } = require('playwright');
const path = require('path');

const dir = path.resolve(__dirname, '..', '1_proposal');

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + path.join(dir, 'proposal.html'), { waitUntil: 'networkidle' });
  await page.pdf({ path: path.join(dir, 'proposal.pdf'), format: 'A4', printBackground: true, preferCSSPageSize: true });
  await browser.close();
  console.log('built proposal.pdf');
})();
