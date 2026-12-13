// Poster (one 16:9 slide, PowerPoint).  Run from this folder:  node build_poster.js
// Needs pptxgenjs (npm install pptxgenjs). Figures are read from ../results/figures.
// Gray [ ] marks text the author still has to write. Export to PDF from PowerPoint to submit.
const pptxgen = require('pptxgenjs');

const F = '맑은 고딕';
const INK = '0B0B0B', INK2 = '52514E', HINT = '8A8A8A', BLUE = '2A78D6', ORANGE = 'EB6834';
const CARD = 'F3F6FA', LINE = 'D6DEE8';

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';                     // 13.33 x 7.5 in
pres.theme = { headFontFace: F, bodyFontFace: F };
pres.title = 'Grokking 포스터';
const s = pres.addSlide();
s.background = { color: 'FFFFFF' };

const T = (text, o) => s.addText(text, { fontFace: F, color: INK, margin: 0, valign: 'top', isTextBox: true, ...o });
const card = (x, y, w, h, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w, h, rectRadius: 0.08, fill: { color: CARD }, line: { color: LINE, width: 0.75 }, objectName: name });
const head = (x, y, w, text) => T(text, { x, y, w, h: 0.32, fontSize: 15, bold: true, color: BLUE });

// ------------------------------------------------------------------ title
T('weight decay와 데이터 양은 뒤늦은 일반화를 얼마나 앞당기는가', { x: 0.5, y: 0.32, w: 12.3, h: 0.55, fontSize: 28, bold: true });
T('딥러닝 텀프로젝트 · 「Grokking: Why? When?」(★★★) · 이정환 · 25011811', { x: 0.5, y: 0.92, w: 12.3, h: 0.3, fontSize: 13, color: INK2 });

// ------------------------------------------------------------------ left column: question + design
const LX = 0.5, LW = 3.75;
card(LX, 1.45, LW, 2.05, 'card-question');
head(LX + 0.2, 1.58, LW - 0.4, '핵심 질문');
T([
  { text: 'grokking: 학습 데이터를 다 외운 뒤 한참 지나서야 test 정확도가 오르는 현상', options: { breakLine: true, color: INK2, fontSize: 11.5 } },
  { text: '질문 1. ', options: { bold: true } },
  { text: 'weight decay를 키우면 지연은 얼마나 줄어드는가?', options: { breakLine: true } },
  { text: '질문 2. ', options: { bold: true } },
  { text: '학습 데이터가 줄면 지연은 어떻게 변하는가?' },
], { x: LX + 0.2, y: 1.98, w: LW - 0.4, h: 1.45, fontSize: 13, paraSpaceAfter: 5 });

card(LX, 3.7, LW, 3.3, 'card-design');
head(LX + 0.2, 3.83, LW - 0.4, '실험 설계');
const rowsD = [
  ['데이터', '(a+b) mod 97, 9,409쌍'],
  ['모델', '2층 MLP 194→256→97'],
  ['학습', 'AdamW, lr 0.001, full-batch'],
  ['기준', 'weight decay 0'],
  ['실험 A', 'weight decay 0 ~ 10 (8가지)'],
  ['실험 B', '데이터 20 ~ 80% (7가지)'],
  ['반복', 'seed 3개, 최대 60,000스텝'],
  ['측정', 'train·test 99% 도달 시점, 지연'],
];
s.addTable(rowsD.map(([k, v]) => [
  { text: k, options: { bold: true, color: INK } },
  { text: v, options: { color: INK2 } },
]), { x: LX + 0.2, y: 4.22, w: LW - 0.4, colW: [0.8, LW - 1.2], fontFace: F, fontSize: 11.5, rowH: 0.33,
  border: { type: 'none' }, margin: [0, 0.02, 0, 0], valign: 'middle' });

// ------------------------------------------------------------------ middle: experiment A + hypotheses
const MX = 4.45, MW = 4.55;
card(MX, 1.45, MW, 3.45, 'card-expA');
head(MX + 0.2, 1.58, MW - 0.4, '실험 A: weight decay (데이터 50%)');
const figW = MW - 0.4, figH = figW * 701 / 1222;
s.addImage({ path: '../results/figures/fig2_weight_decay_sweep.png', x: MX + 0.2, y: 1.95, w: figW, h: figH,
  altText: '실험 A: weight decay별 memorized 시점과 generalized 시점' });
T('주황: train 99% (memorized) · 파랑: test 99% (generalized) · ▲: 60,000스텝 안에 미도달', { x: MX + 0.2, y: 1.95 + figH + 0.06, w: figW, h: 0.3, fontSize: 10, color: INK2 });

card(MX, 5.1, MW, 1.9, 'card-hypothesis');
head(MX + 0.2, 5.22, MW - 0.4, '실험 전 가설과 비교');
const hyp = [
  ['weight decay ↑ → 지연 ↓', '일부 맞음'],
  ['weight decay 0은 일반화되지 않음', '맞음'],
  ['memorized 시점은 decay와 무관', '약할 때만 맞음'],
  ['일반화 때 L2 norm 감소', '다름'],
];
s.addTable(hyp.map(([k, v]) => [
  { text: k, options: { color: INK } },
  { text: v, options: { bold: true, color: v === '맞음' ? BLUE : v === '다름' ? ORANGE : INK2, align: 'right' } },
]), { x: MX + 0.2, y: 5.6, w: MW - 0.4, colW: [MW - 1.75, 1.35], fontFace: F, fontSize: 11.5, rowH: 0.32,
  border: { type: 'none' }, margin: [0, 0.02, 0, 0], valign: 'middle' });

// ------------------------------------------------------------------ right: experiment B + conclusion
const RX = 9.2, RW = 3.63;
card(RX, 1.45, RW, 3.45, 'card-expB');
head(RX + 0.2, 1.58, RW - 0.4, '실험 B: 데이터 비율 (decay 1)');
const fW = RW - 0.4, fH = fW * 701 / 1222;
s.addImage({ path: '../results/figures/fig3_train_fraction_sweep.png', x: RX + 0.2, y: 1.95, w: fW, h: fH,
  altText: '실험 B: 학습 데이터 비율별 memorized 시점과 generalized 시점' });
T('데이터 30% → 80%: 일반화 21,700 → 910스텝 · 20%는 3개 seed 모두 미도달', { x: RX + 0.2, y: 1.95 + fH + 0.06, w: fW, h: 0.5, fontSize: 10, color: INK2 });

card(RX, 5.1, RW, 1.9, 'card-conclusion');
head(RX + 0.2, 5.22, RW - 0.4, '결론');
T([
  { text: '질문 1. ', options: { bold: true } },
  { text: 'decay 2에서 5로 높이자 지연이 3,610스텝에서 6,040스텝으로 늘었다. weight를 너무 강하게 줄이면 학습 데이터에 맞추는 과정부터 느려질 수 있다.', options: { breakLine: true } },
  { text: '질문 2. ', options: { bold: true } },
  { text: '여기에 한 줄 입력', options: { color: HINT } },
], { x: RX + 0.2, y: 5.58, w: RW - 0.4, h: 1.35, fontSize: 11.5, paraSpaceAfter: 4 });

pres.writeFile({ fileName: '포스터.pptx' }).then(() => {
  // drop ZIP folder entries: some cloud services refuse files that have them
  require('child_process').execSync("zip -dq '포스터.pptx' '*/' || true");
  console.log('built 포스터.pptx');
});
