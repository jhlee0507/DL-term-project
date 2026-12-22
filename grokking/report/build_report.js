// Final report (Word, A4).  Run from this folder:  NODE_PATH=$(npm root -g) node build_report.js
// Figures are read from ../results/figures and harness.png. Gray [ ] marks text the author still has to write.
const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, LevelFormat, ShadingType, VerticalAlign, LineRuleType, ImageRun, PageBreak,
  Footer, PageNumber,
} = require('docx');

const FONT = { ascii: '맑은 고딕', hAnsi: '맑은 고딕', eastAsia: '맑은 고딕', cs: '맑은 고딕' };
const INK = '0B0B0B', INK2 = '52514E', RULE = 'C3C2B7', HEAD = 'F0EFEC', HINT = '8A8A8A';
const PAGE_W = 11906, PAGE_H = 16838, SIDE = 1080, TOPBOT = 960;
const CW = PAGE_W - 2 * SIDE;
const exact = (line) => ({ line, lineRule: LineRuleType.EXACT });

function runs(text, o = {}) {
  return text.split('**').map((t, i) => ({ t, b: i % 2 === 1 })).filter((x) => x.t)
    .map((x) => new TextRun({ font: FONT, text: x.t, bold: x.b || o.bold, size: o.size, color: o.color }));
}
const p = (text, o = {}) => new Paragraph({
  children: runs(text, o), alignment: o.align ?? AlignmentType.BOTH,
  spacing: { before: o.before ?? 0, after: o.after ?? 80, ...exact(o.line ?? 280) },
  numbering: o.bullet ? { reference: 'bullets', level: 0 } : o.num ? { reference: 'refs', level: 0 } : o.prompt ? { reference: 'prompts', level: 0 } : undefined,
  keepNext: o.keepNext,
});
const hint = (text) => p(`[${text}]`, { color: HINT, after: 100 });
const h1 = (text) => new Paragraph({ children: [new TextRun({ font: FONT, text, bold: true, size: 26 })],
  keepNext: true, spacing: { before: 240, after: 90, ...exact(340) } });
const h2 = (text) => new Paragraph({ children: [new TextRun({ font: FONT, text, bold: true, size: 21 })],
  keepNext: true, spacing: { before: 160, after: 60, ...exact(300) } });
const none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
const line = (c) => ({ style: BorderStyle.SINGLE, size: 4, color: c });

function table(widths, rows, o = {}) {
  const size = o.size ?? 17;
  const cell = (text, w, head, j) => {
    const isHint = !head && text.startsWith('[');
    return new TableCell({
      width: { size: w, type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
      margins: { top: 35, bottom: 35, left: 80, right: 80 },
      shading: head ? { type: ShadingType.CLEAR, fill: HEAD, color: 'auto' } : undefined,
      borders: { top: none, left: none, right: none, bottom: line(head ? '898781' : RULE) },
      children: [new Paragraph({
        children: runs(text, { bold: head || (o.boldFirst && j === 0), size, color: isHint ? HINT : undefined }),
        alignment: (o.center && j > 0) ? AlignmentType.CENTER : AlignmentType.LEFT,
        spacing: { after: 0, ...exact(o.line ?? 250) },
      })],
    });
  };
  return new Table({
    width: { size: widths.reduce((a, b) => a + b), type: WidthType.DXA }, columnWidths: widths,
    borders: { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none },
    rows: rows.map((r, i) => new TableRow({ cantSplit: true, tableHeader: i === 0, children: r.map((t, j) => cell(t, widths[j], i === 0, j)) })),
  });
}
const gap = () => new Paragraph({ children: [], spacing: { after: 0, ...exact(100) } });

// figure: width in cm, keeps aspect ratio; caption below
function figure(file, pxW, pxH, cm, caption) {
  const w = Math.round(cm / 2.54 * 96), hgt = Math.round(w * pxH / pxW);
  return [
    new Paragraph({ children: [new ImageRun({ type: 'png', data: fs.readFileSync(file), transformation: { width: w, height: hgt } })],
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 60, after: 40 } }),
    p(caption, { size: 16, color: INK2, line: 230, after: 120, align: AlignmentType.LEFT }),
  ];
}
const tcap = (text) => p(text, { size: 16, color: INK2, line: 230, before: 40, after: 120, align: AlignmentType.LEFT });

// ---------------------------------------------------------------- header
const header = [
  new Paragraph({ children: [new TextRun({ font: FONT, text: '텀 프로젝트 최종 보고서', bold: true, size: 32 })], spacing: { after: 30, ...exact(440) } }),
  new Paragraph({ children: [new TextRun({ font: FONT, text: 'Title : weight decay와 데이터 양은 뒤늦은 일반화를 얼마나 앞당기는가', bold: true, size: 26 })], spacing: { after: 20, ...exact(360) } }),
  new Paragraph({ children: [new TextRun({ font: FONT, text: 'Topic : 「Grokking: Why? When?」(★★★)', bold: true, size: 26 })], spacing: { after: 20, ...exact(360) } }),
  new Paragraph({ children: [new TextRun({ font: FONT, text: '', bold: true, size: 22 })],
    border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: RULE, space: 4 } }, spacing: { after: 60, ...exact(310) } }),
];

// ---------------------------------------------------------------- 1. intro
const intro = [
  h1('1. 서론'),
  p('훈련 데이터를 외운 뒤 한참 지나서야 처음 보는 문제의 정답률이 오르는 현상을 grokking이라 한다 [1].'),
  hint('작성: 이 현상이 왜 궁금했는지. 수업에서 배운 과적합·조기 종료와 어떻게 다른지 연결하면 좋음'),
  p('이 프로젝트에서 답하려는 질문은 다음 두 가지다.', { after: 40 }),
  p('**질문 1.** weight decay를 키우면 지연은 얼마나 줄어드는가? weight decay가 없으면 generalization은 일어나지 않는가?', { bullet: true, after: 30 }),
  p('**질문 2.** 학습 데이터 비율을 줄이면 지연은 어떻게 변하는가? generalization이 일어나지 않는 최소 비율이 있는가?', { bullet: true, after: 80 }),
];

// ---------------------------------------------------------------- 2. related
const related = [
  h1('2. 관련 자료'),
  hint('작성: 참고 자료 [1]~[3]이 각각 무엇을 했는지 한두 문장씩. [1]은 직접 읽고 쓸 것'),
  hint('작성: 참고 자료와 내 실험이 어떻게 다른지 (모델: Transformer vs 2층 MLP, 바꾼 조건, 측정한 값 등)'),
];

// ---------------------------------------------------------------- 3. data
const data = [
  h1('3. 데이터'),
  table([2000, CW - 2000], [
    ['항목', '내용'],
    ['출처', '외부 데이터 없음. 코드로 직접 생성'],
    ['구성', '0~96 사이의 두 정수 (a, b)로 만들 수 있는 모든 쌍 9,409개. 정답은 (a+b) mod 97 (97개 클래스)'],
    ['분할', 'seed마다 무작위로 섞어 앞부분을 train, 나머지를 test로 사용'],
    ['크기', 'train 비율 20 / 30 / 40 / 50 / 60 / 70 / 80%일 때 train 1,882 / 2,823 / 3,764 / 4,704 / 5,645 / 6,586 / 7,527쌍, 나머지가 test'],
    ['전처리', 'a와 b를 각각 97차원 one-hot으로 바꿔 이어 붙인 194차원 벡터'],
  ], { boldFirst: true }),
];

// ---------------------------------------------------------------- 4. method
const method = [
  h1('4. 방법'),
  table([2000, CW - 2000], [
    ['항목', '내용'],
    ['모델', '2층 MLP: Linear(194→256) → ReLU → Linear(256→97)'],
    ['학습', 'AdamW, learning rate 0.001, full-batch, cross-entropy 손실, 학습 1회 최대 60,000스텝'],
    ['비교 대상', 'weight decay = 0인 같은 모델(기준 모델, baseline)'],
    ['반복', '조건마다 seed 3개 (seed가 데이터 분할과 초기값을 함께 정함)'],
    ['측정값', 'memorized 시점: train 정확도가 처음 99%를 넘은 스텝 / generalized 시점: test 정확도가 처음 99%를 넘은 스텝 / 지연(delay): 둘의 차이 / 가중치 전체의 L2 norm'],
    ['실행 환경', 'Google Colab, NVIDIA T4 GPU. 42회 학습에 총 약 27분'],
  ], { boldFirst: true }),
  gap(),
  table([2000, 4800, CW - 6800], [
    ['실험', '바꾸는 것', '고정하는 것'],
    ['A. weight decay', '0(기준), 0.1, 0.2, 0.5, 1, 2, 5, 10', '학습 데이터 비율 50%'],
    ['B. 데이터 비율', '20, 30, 40, 50, 60, 70, 80%', 'weight decay 1'],
  ], { boldFirst: true }),
  tcap('**표 1.** 실험 조건. 실험 A 24회, 실험 B는 A와 겹치는 조건(weight decay 1, 데이터 50%)을 빼고 18회, 총 42회 학습.'),
];

// ---------------------------------------------------------------- 5. experiments
const A_ROWS = [
  ['0 (기준)', '340', '–', '–', '3/3', '22.3%'],
  ['0.1', '340', '29,300', '28,960', '0/3', '99.8%'],
  ['0.2', '340', '18,300', '17,960', '0/3', '99.9%'],
  ['0.5', '350', '9,600', '9,250', '0/3', '99.8%'],
  ['1', '370', '5,750', '5,380', '0/3', '99.9%'],
  ['2', '410', '4,020', '3,610', '0/3', '100.0%'],
  ['5', '630', '6,700', '6,040', '0/3', '99.5%'],
  ['10', '13,900', '–', '–', '3/3', '88.0%'],
];
const B_ROWS = [
  ['20% (1,882)', '240', '–', '–', '3/3', '3.5%'],
  ['30% (2,823)', '300', '21,700', '21,400', '0/3', '99.9%'],
  ['40% (3,764)', '350', '10,700', '10,340', '0/3', '99.9%'],
  ['50% (4,704)', '370', '5,750', '5,380', '0/3', '99.9%'],
  ['60% (5,645)', '360', '2,570', '2,210', '0/3', '99.9%'],
  ['70% (6,586)', '340', '1,530', '1,200', '0/3', '99.9%'],
  ['80% (7,527)', '300', '910', '610', '0/3', '100.0%'],
];
const resW = [2000, 1470, 1470, 1470, 1200, CW - 2000 - 4410 - 1200];
const resHead = (first) => [first, 'memorized', 'generalized', '지연', '미도달', 'test 정확도'];

const experiments = [
  h1('5. 실험 및 분석'),
  h2('5.1 기준 모델과 weight decay 1의 비교'),
  ...figure('../results/figures/fig1_baseline_vs_weight_decay.png', 1783, 617, 16.2,
    '**그림 1.** 데이터 50%, seed 0. 왼쪽은 기준 모델(weight decay 0), 오른쪽은 weight decay 1. 주황은 train 정확도, 파랑은 test 정확도, 점선은 memorized·generalized 시점. 가로축은 로그 스케일.'),
  hint('작성: 두 모델이 언제 학습 데이터를 다 외우는지, 그 뒤 test 정확도가 어떻게 되는지'),

  h2('5.2 실험 A: weight decay'),
  ...figure('../results/figures/fig2_weight_decay_sweep.png', 1222, 701, 11.5,
    '**그림 2.** weight decay별 memorized 시점(주황)과 generalized 시점(파랑). 점은 seed 하나, 선은 seed 3개의 중앙값, ▲는 60,000스텝 안에 도달하지 못한 seed 수.'),
  table(resW, [resHead('weight decay'), ...A_ROWS], { center: true, size: 16, line: 235 }),
  tcap('**표 2.** 실험 A (데이터 50%). 스텝 수는 seed 3개의 중앙값, 미도달은 60,000스텝 안에 test 99%에 못 미친 seed 수(3개 중), test 정확도는 학습 종료 시 평균. –는 도달한 seed가 없음.'),
  p('학습 비율이 50%일 때 가중치 감쇠 계수 2에서 지연이 가장 짧았다. weight decay가 클수록 지연이 짧아진다는 가설은 0.1에서 2까지 성립했다. 5에서는 지연이 다시 길어졌다. 계수 0과 10에서는 세 번 모두 6만 스텝 안에 일반화하지 못했다.'),
  p('decay 2에서 5로 높이자 지연이 3,610스텝에서 6,040스텝으로 늘었다. decay 10에서는 memorize까지도 13,900스텝이 걸렸다. weight를 너무 강하게 줄이면 학습 데이터에 맞추는 과정부터 느려질 수 있다.'),

  h2('5.3 실험 B: 학습 데이터 비율'),
  ...figure('../results/figures/fig3_train_fraction_sweep.png', 1222, 701, 11.5,
    '**그림 3.** 학습 데이터 비율별 memorized 시점(주황)과 generalized 시점(파랑), weight decay 1. 표기는 그림 2와 같다.'),
  table(resW, [resHead('데이터 비율 (train 수)'), ...B_ROWS], { center: true, size: 16, line: 235 }),
  tcap('**표 3.** 실험 B (weight decay 1). 표기는 표 2와 같다.'),
  p('학습 비율을 30%에서 80%로 높이자 일반화가 20,790스텝 빨라졌다. 암기 시점은 둘 다 같았다. 계수를 1로 고정하고 학습 비율을 30%에서 80%로 높이자 지연이 약 97% 줄었다. 학습 비율이 20%일 때는 세 번 모두 6만 스텝 안에 일반화하지 못했다.'),
  hint('작성: 데이터가 많을수록 왜 일반화가 빨라지는지, 일반화가 일어나는 최소 비율에 대해 알 수 있는 것'),

  h2('5.4 가중치 L2 norm의 변화'),
  ...figure('../results/figures/fig4_weight_norm.png', 1263, 1018, 11.0,
    '**그림 4.** 학습 중 test 정확도(위)와 가중치 전체의 L2 norm(아래), 데이터 50%, seed 0. 색은 weight decay, 점선은 기준 모델, 동그라미는 generalized 시점. 가로축은 로그 스케일.'),
  p('참고 수치: weight decay 1에서 L2 norm은 memorized 시점 평균 93, generalized 시점 평균 105(seed 3개). 기준 모델은 60,000스텝에 평균 1,140.', { size: 17, color: INK2, line: 250 }),
  p('학습 비율 50%, weight decay 1에서 일반화할 때 가중치의 L2 노름이 줄어들 것으로 예상했다. 실제 평균은 암기 시점의 약 93에서 일반화 시점의 약 105로 늘었다.'),
  hint('작성: norm이 예상과 달리 줄지 않은 이유에 대한 생각'),

  h2('5.5 실험 전 가설과 결과 비교'),
  p('실험 전에 세운 가설과 실제 결과를 비교하면 표 4와 같다.', { after: 60, keepNext: true }),
  table([2300, 2500, 3150, CW - 7950], [
    ['질문', '실험 전 가설', '실제 결과', '맞음 / 다름'],
    ['weight decay를 키우면 지연(delay)은 어떻게 변하는가?', 'decay가 클수록 암기 후 일반화까지 덜 걸릴 것이다.', 'weight decay 0.1 → 2에서 지연 28,960 → 3,610. 5에서 6,040, 10은 미도달', '일부 맞음'],
    ['weight decay 0(기준)은 60,000스텝 안에 일반화되는가?', 'decay가 0이면 6만 스텝 안에 test 정확도 99%에 이르기 어려울 것이다.', 'seed 3개 모두 미도달. 60,000스텝에서 test 22.3%', '맞음'],
    ['memorized 시점도 weight decay에 따라 달라지는가?', 'decay를 바꿔도 학습 데이터를 외우는 시점은 비슷할 것이다.', '0 ~ 1: 340 ~ 370. 2: 410, 5: 630, 10: 13,900', '약할 때만 맞음'],
    ['test 정확도가 오를 때 가중치 L2 norm은 어떻게 변하는가?', 'decay 1에서는 test 정확도가 99%에 가까워질 때 L2 norm이 줄어들 것이다.', 'decay 1에서 암기 시점 평균 93 → 일반화 시점 105. 세 seed 모두 test 99% 도달 직전 50스텝 동안에도 소폭 증가.', '다름'],
  ], { size: 16, line: 230 }),
  tcap('**표 4.** 실험 전 가설과 실제 결과 (데이터 50%).'),

  h2('5.6 실패 사례와 그 이유'),
  table([2400, 3200, CW - 5600], [
    ['실패한 조건', '결과', '이유 (추측)'],
    ['weight decay 0 (기준)', '3개 seed 모두 60,000스텝 안에 미도달, 종료 시 test 22.3%', '[작성]'],
    ['weight decay 10', 'memorized 시점 13,900스텝, 종료 시 test 88.0%', 'weight를 너무 강하게 줄이면 학습 데이터에 맞추는 과정부터 느려질 수 있다.'],
    ['데이터 20%', '3개 seed 모두 미도달, 종료 시 test 3.5%', '[작성]'],
    ['[예상과 달랐던 것이 더 있으면 추가]', '', ''],
  ], { line: 250 }),
  gap(),
  hint('작성: 한계. 예: "미도달"은 60,000스텝 안에서의 결과라 더 오래 학습하면 될 수도 있음, 모델 하나·학습률 하나에서만 실험함 등'),
];

// ---------------------------------------------------------------- 6. conclusion
const conclusion = [
  h1('6. 결론'),
  p('**배운 것.**', { after: 20 }),
  p('학습 비율이 50%일 때 가중치 감쇠 계수 2에서 지연이 가장 짧았다. 계수를 1로 고정하고 학습 비율을 30%에서 80%로 높이자 지연이 약 97% 줄었다.'),
  hint('작성: 이 프로젝트에서 새로 알게 된 것'),
  p('**다음에 해볼 것.**', { after: 20 }),
  p('이 실험은 손실 함수로 cross-entropy만 썼다. 교수님께서 MSE를 쓰면 실험 결과가 다를 것이라고 하셨으므로, 손실 함수를 MSE로 바꿔 비교해 본다.'),
  hint('작성: 시간이 더 있으면 해보고 싶은 실험 (예: 실패 조건을 더 오래 학습, 다른 학습률, Transformer 등)'),
];

// ---------------------------------------------------------------- references
const refs = [
  h1('참고 자료'),
  p('A. Power, Y. Burda, H. Edwards, I. Babuschkin, V. Misra, "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets", arXiv:2201.02177, 2022.', { num: true, size: 17, line: 250, after: 40, align: AlignmentType.LEFT }),
  p('A. Gromov, "Grokking modular arithmetic", arXiv:2301.02679, 2023.', { num: true, size: 17, line: 250, after: 40, align: AlignmentType.LEFT }),
  p('N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt, "Progress measures for grokking via mechanistic interpretability", ICLR 2023.', { num: true, size: 17, line: 250, after: 40, align: AlignmentType.LEFT }),
];

// ---------------------------------------------------------------- appendix
const appendix = [
  new Paragraph({ children: [new PageBreak()] }),
  h1('부록 A. AI 사용 기록 (코드)'),
  table([1900, 2300, 3300, CW - 7500], [
    ['도구', '쓴 곳', 'AI가 한 것', '내가 한 것'],
    ['Claude Code (Anthropic)', 'grokking.py', '데이터 생성, 2층 MLP, 학습 루프, 측정값(memorized·generalized 시점, L2 norm) 코드 작성', '코드 이해, Colab에서 실행'],
    ['Claude Code', 'run_experiments.py', '실험 A·B 조건 목록과 반복 실행, Google Drive 저장, 끊긴 뒤 이어서 실행하는 기능 작성', '실험 A·B 42회 실행 (Colab T4 GPU)'],
    ['Claude Code', 'analyze.py, plots.py', '조건별 표와 그래프 4개를 만드는 코드 작성', '결과 해석'],
    ['Claude Code', 'colab.ipynb', 'Colab 실행 순서를 담은 노트북 작성', '노트북 실행'],
  ], { size: 16, line: 235 }),
  gap(),
  p('**주요 프롬프트**', { after: 30 }),
  p('"이 repository에 test 폴더를 만들고 그 내부에서 너가 직접 이 텀프로젝트 6주차까지의 과정을 전부 다 진행해라. 주제 선정부터 최종보고서, 코드까지. …" (처음 코드가 만들어진 요청. 이때 만든 시험 진행본은 이후 삭제했고, 이 보고서의 실험 42회는 Colab에서 직접 다시 실행했다.)', { prompt: true, size: 17, line: 250, after: 40 }),
  p('"1. 모든 작업은 내가 Colab으로 돌려볼 것이다. 2. 중간점검때 제출해야할 자료물이 무엇인가? 3. 현재 repository에서 수정해야할 부분은?"', { prompt: true, size: 17, line: 250, after: 40 }),
  p('"전부 수정해." (GPU 사용, Google Drive 저장, 제안서에 맞춘 실험 정리, Colab 노트북 추가)', { prompt: true, size: 17, line: 250, after: 80 }),
  p('**실험 하네스 구조**', { after: 30, keepNext: true }),
  ...figure('harness.png', 1528, 794, 15.5,
    '**그림 A1.** 실험을 실행하고 결과를 모으는 구조. 파란 상자는 학습을 실행하는 코드, 주황 상자는 결과 저장과 집계. Colab 노트북이 run_experiments.py를 부르고, run_experiments.py가 조건마다 grokking.py의 학습 1회를 실행해 결과를 Google Drive에 JSON으로 저장한다. analyze.py와 plots.py가 이 파일들을 읽어 표와 그래프를 만든다.'),
  h1('부록 B. 참고한 코드의 출처'),
  p('외부 코드나 공개 저장소의 코드는 사용하지 않았다. 모든 코드는 PyTorch, NumPy, Matplotlib의 공개 API로 작성했다. 코드: https://github.com/jhlee0507/DL-term-project', { size: 18 }),
];

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 19, color: INK } } } },
  numbering: { config: [
    { reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 320, hanging: 200 } } } }] },
    { reference: 'refs', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '[%1]', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 420, hanging: 420 } }, run: { font: FONT } } }] },
    { reference: 'prompts', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 320, hanging: 320 } }, run: { font: FONT } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: TOPBOT, bottom: TOPBOT, left: SIDE, right: SIDE } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ font: FONT, size: 16, color: INK2, children: [PageNumber.CURRENT] })] })] }) },
    children: [...header, ...intro, ...related, ...data, ...method, ...experiments, ...conclusion, ...refs, ...appendix],
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync('최종보고서.docx', b); console.log('built'); });
