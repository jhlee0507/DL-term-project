// Render the HTML sources of each deliverable to PDF with headless Chromium.
//   node build_pdfs.js            -> builds every document
//   node build_pdfs.js proposal   -> builds only the ones whose name matches
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');

const root = path.resolve(__dirname, '..');
const docs = [
  { name: 'proposal', html: '1_proposal/proposal.html', pdf: '1_proposal/proposal.pdf' },
  { name: 'midterm', html: '2_midterm/midterm_report.html', pdf: '2_midterm/midterm_report.pdf' },
  { name: 'poster', html: '3_poster/poster.html', pdf: '3_poster/poster.pdf', poster: true },
  { name: 'report', html: '4_final_report/final_report.html', pdf: '4_final_report/final_report.pdf' },
];

(async () => {
  const only = process.argv.slice(2);
  const browser = await chromium.launch();
  for (const d of docs) {
    if (only.length && !only.includes(d.name)) continue;
    const src = path.join(root, d.html);
    if (!fs.existsSync(src)) continue;
    const page = await browser.newPage();
    await page.goto('file://' + src, { waitUntil: 'networkidle' });
    const opts = d.poster
      ? { width: '1920px', height: '1080px', printBackground: true, pageRanges: '1' }
      : { format: 'A4', printBackground: true, preferCSSPageSize: true };
    await page.pdf({ path: path.join(root, d.pdf), ...opts });
    await page.close();
    console.log('built', d.pdf);
  }
  await browser.close();
})();
