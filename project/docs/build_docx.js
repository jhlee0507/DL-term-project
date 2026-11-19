// Build the proposal as a Word file:  node build_docx.js
// Writes ../1_proposal/proposal.docx (A4, one page).
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, LevelFormat, ShadingType, VerticalAlign,
} = require('docx');

const FONT = { ascii: 'Malgun Gothic', hAnsi: 'Malgun Gothic', eastAsia: 'Malgun Gothic', cs: 'Malgun Gothic' };
const INK = '0B0B0B', INK2 = '52514E', RULE = 'C3C2B7', HEAD_FILL = 'F0EFEC';
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1020;       // A4, 18 mm margins (DXA)
const CONTENT_W = PAGE_W - 2 * MARGIN;
const BODY = 19;                                           // 9.5 pt, in half-points

// "plain **bold** plain" -> runs
function runs(text, opts = {}) {
  return text.split('**').map((part, i) => new TextRun({ text: part, bold: i % 2 === 1, ...opts }))
    .filter((r, i) => text.split('**')[i] !== '');
}
const p = (text, extra = {}) => new Paragraph({
  children: runs(text), alignment: AlignmentType.BOTH, spacing: { after: 90, line: 290 }, ...extra,
});
const h = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, size: 23 })], keepNext: true, spacing: { before: 190, after: 70 },
});
const bullet = (text) => new Paragraph({
  children: runs(text), numbering: { reference: 'bullets', level: 0 }, spacing: { after: 50, line: 290 },
});
const ref = (text) => new Paragraph({
  children: runs(text, { size: 17 }), numbering: { reference: 'refs', level: 0 }, spacing: { after: 30, line: 260 },
});

const line = (color) => ({ style: BorderStyle.SINGLE, size: 4, color });
const none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
function table(widths, header, rows) {
  const cell = (text, w, isHead) => new TableCell({
    width: { size: w, type: WidthType.DXA },
    verticalAlign: VerticalAlign.TOP,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    shading: isHead ? { type: ShadingType.CLEAR, fill: HEAD_FILL, color: 'auto' } : undefined,
    borders: { top: none, left: none, right: none, bottom: line(isHead ? '898781' : RULE) },
    children: [new Paragraph({ children: runs(text, { bold: isHead, size: 18 }), spacing: { after: 0, line: 270 } })],
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    borders: { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none },
    rows: [header, ...rows].map((r, i) => new TableRow({ children: r.map((t, j) => cell(t, widths[j], i === 0)) })),
  });
}
const gap = () => new Paragraph({ children: [], spacing: { after: 0, line: 120 } });

const W1 = [2170, CONTENT_W - 2170];
const W2 = [2170, CONTENT_W - 2170 - 2800, 2800];

const children = [
  new Paragraph({
    children: [new TextRun({ text: '제안서: weight decay와 데이터 양은 뒤늦은 일반화를 얼마나 앞당기는가', bold: true, size: 29 })],
    spacing: { after: 60 },
  }),
  new Paragraph({
    children: [new TextRun({
      text: '딥러닝 텀프로젝트 · 주제 「Grokking: Why? When?」(★★★) · 이름: ________ · 학번: ________', color: INK2, size: 18,
    })],
    border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: RULE, space: 4 } },
    spacing: { after: 120 },
  }),

  h('1. 주제와 탐구 질문'),
  p('Grokking은 모델이 학습 데이터를 먼저 전부 외우고, 한참 뒤에야 test 정확도가 올라가는 현상이다 [1]. 이 프로젝트는 2층 MLP로 (a+b) mod 97을 학습시켜 이 현상을 재현하고, "외운 시점"과 "일반화된 시점" 사이의 간격(이하 **지연**)이 무엇에 의해 정해지는지 측정한다. 도전 과제이므로 안내문의 권고대로 실험을 두 개로 제한한다.'),
  bullet('**질문 1.** weight decay를 키우면 지연은 얼마나 줄어드는가? weight decay가 없으면 일반화는 일어나지 않는가?'),
  bullet('**질문 2.** 학습 데이터 비율을 줄이면 지연은 어떻게 변하는가? 일반화가 일어나지 않는 최소 비율이 있는가?'),

  h('2. 데이터, 모델, 비교 기준'),
  table(W1, ['항목', '내용'], [
    ['데이터', '0~96 사이의 두 정수 (a, b)로 만들 수 있는 9,409쌍 전체. 정답은 (a+b) mod 97. 코드로 생성하고 무작위로 train/test로 나눈다.'],
    ['입력 표현', 'a와 b를 각각 one-hot(97차원)으로 바꿔 이어 붙인 194차원 벡터.'],
    ['모델', '2층 MLP: Linear(194→256) → ReLU → Linear(256→97). 참고 논문 [1]은 Transformer를 썼지만, 2층 MLP에서도 같은 현상이 보고되어 있다 [2].'],
    ['학습', 'AdamW, 학습률 0.001, full-batch, cross-entropy 손실.'],
    ['비교 기준(baseline)', 'weight decay = 0인 같은 모델(정규화가 전혀 없는 학습). 모든 조건을 이 기준과 비교한다.'],
  ]),

  h('3. 바꿔 볼 실험 조건'),
  table(W2, ['실험', '바꾸는 것', '고정하는 것'], [
    ['A. weight decay', '0(기준), 0.1, 0.2, 0.5, 1, 2, 5, 10', '학습 데이터 비율 50%'],
    ['B. 데이터 비율', '20, 30, 40, 50, 60, 70, 80%', 'weight decay 1'],
  ]),
  gap(),
  p('모델 구조, 학습률, 옵티마이저는 모든 실험에서 같다. 각 조건은 데이터 분할과 초기값을 바꾼 seed 3개로 반복한다. 학습 1회는 최대 60,000스텝으로 제한하고, 그 안에 일반화되지 않으면 "미도달"로 기록한다.'),

  h('4. 평가 방법'),
  bullet('**측정값.** train 정확도가 처음 99%를 넘은 스텝(암기 시점), test 정확도가 처음 99%를 넘은 스텝(일반화 시점), 둘의 차이(지연).'),
  bullet('**그래프.** ① 기준 모델과 weight decay 모델의 train/test 정확도 곡선(가로축 로그 스케일) ② weight decay 대 지연 ③ 데이터 비율 대 일반화 시점.'),
  bullet('**표.** 조건별 암기 시점·일반화 시점·지연의 seed 중앙값과 범위, 미도달 횟수.'),
  bullet('**"왜?"를 위한 기록.** 학습 중 전체 가중치의 L2 노름과, 첫 층 가중치를 푸리에 변환했을 때 한 주파수에 몰린 정도를 함께 저장해, 일반화 시점에 모델 안에서 무엇이 바뀌는지 본다 [3].'),

  h('참고 자료'),
  ref('A. Power, Y. Burda, H. Edwards, I. Babuschkin, V. Misra, "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets", arXiv:2201.02177, 2022. (프로젝트 목록 참고 자료 1)'),
  ref('A. Gromov, "Grokking modular arithmetic", arXiv:2301.02679, 2023.'),
  ref('N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt, "Progress measures for grokking via mechanistic interpretability", ICLR 2023.'),
];

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: BODY, color: INK } } } },
  numbering: {
    config: [
      { reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 340, hanging: 220 } } } }] },
      { reference: 'refs', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 340, hanging: 260 } }, run: { size: 17 } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    children,
  }],
});

const out = path.resolve(__dirname, '..', '1_proposal', 'proposal.docx');
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log('built', out); });
