// Render the proposal to PDF with headless Chromium.
//   node build_pdfs.js
// Writes two files next to the HTML source:
//   proposal_draft.pdf  parts to rewrite or fill in are highlighted
//   proposal.pdf        the same text without highlights
const { chromium } = require('playwright');
const path = require('path');

const dir = path.resolve(__dirname, '..', '1_proposal');

(async () => {
  const browser = await chromium.launch();
  for (const [file, draft] of [['proposal_draft.pdf', true], ['proposal.pdf', false]]) {
    const page = await browser.newPage();
    await page.goto('file://' + path.join(dir, 'proposal.html'), { waitUntil: 'networkidle' });
    if (!draft) await page.evaluate(() => document.body.classList.remove('draft'));
    await page.pdf({ path: path.join(dir, file), format: 'A4', printBackground: true, preferCSSPageSize: true });
    await page.close();
    console.log('built', file);
  }
  await browser.close();
})();
