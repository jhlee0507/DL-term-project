# 딥러닝 텀프로젝트: Grokking

주제 「Grokking: Why? When?」(★★★)

2층 MLP로 `(a+b) mod 97`을 학습시켜, 학습 데이터를 다 외운 시점(memorized 시점)과 test 정확도가 오르는 시점(generalized 시점) 사이의 지연이 weight decay와 학습 데이터 양에 따라 어떻게 달라지는지 측정한다.

## 실험

| 실험 | 바꾸는 것 | 고정하는 것 | 학습 횟수 |
|---|---|---|---|
| A | weight decay 0(기준), 0.1, 0.2, 0.5, 1, 2, 5, 10 | 데이터 비율 50% | 24 |
| B | 데이터 비율 20, 30, 40, 50, 60, 70, 80% | weight decay 1 | 21 (A와 1개 조건 겹침) |

공통 설정: Linear(194→256) → ReLU → Linear(256→97), AdamW, 학습률 0.001, full-batch, 조건마다 seed 3개, 학습 1회 최대 60,000스텝.
측정값: train 정확도가 처음 99%를 넘은 스텝(memorized), test 정확도가 처음 99%를 넘은 스텝(generalized), 둘의 차이(지연), 가중치 전체의 L2 norm.

## 폴더 구성

```
grokking/
  colab.ipynb            Colab에서 실험 A, B를 돌리고 표와 그래프를 만드는 노트북
  code/
    grokking.py          데이터 생성, 모델, 학습 1회 (GPU가 있으면 GPU 사용)
    run_experiments.py   실험 A, B 실행. 학습 1회당 JSON 파일 1개
    analyze.py           조건별 표 (summary_runs.csv, summary_conditions.csv)
    plots.py             그래프 4개 (fig1~fig4)
    requirements.txt
  results/               Colab(T4 GPU)에서 실행한 실험 A, B 결과 42회
    runs/                학습 1회당 JSON 1개 (설정, 측정값, 학습 곡선)
    summary_runs.csv     학습별 요약
    summary_conditions.csv  조건별 요약 (seed 3개 합산)
    figures/             fig1~fig4
  report/
    최종보고서.docx      최종 보고서 (회색 [작성: …] 칸은 직접 작성)
    build_report.js      보고서를 만드는 스크립트
    harness.png          실험 하네스 구조도 (부록 A)
  poster/
    포스터.pptx          포스터 1장 (16:9)
    build_poster.js      포스터를 만드는 스크립트
```

## Colab에서 실행

1. `grokking/colab.ipynb`를 Colab에서 연다 (GitHub에서 파일을 연 뒤 주소의 `github.com`을 `colab.research.google.com/github`로 바꾸거나, Colab의 `파일 → 노트북 열기 → GitHub`).
2. `런타임 → 런타임 유형 변경`에서 GPU를 고른다.
3. 위에서부터 셀을 차례로 실행한다.

결과는 Google Drive의 `grokking_results/`에 저장된다. 세션이 끊기면 1~3번 셀을 다시 실행한 뒤 실험 셀을 다시 실행하면 되고, 이미 끝난 학습은 건너뛴다.

## 직접 실행 (Colab 노트북 셀 안이나 터미널)

학습 1회를 돌려 곡선을 출력한다.

```bash
cd grokking/code && python grokking.py --wd 1 --frac 0.5
```

실험을 돌린다. `A`, `B` 중 하나만 적으면 그 실험만 돌린다.

```bash
python run_experiments.py A B --results 결과폴더
```

표와 그래프를 만든다.

```bash
python analyze.py --results 결과폴더 && python plots.py --results 결과폴더
```

`--results`를 생략하면 `grokking/results/`에 저장한다. GPU가 있으면 학습을 하나씩 차례로, 없으면 CPU 코어 수만큼 동시에 돌린다.

## 보고서와 포스터 다시 만들기

`report/`, `poster/` 폴더 안에서 실행한다 (Node.js와 npm 패키지 `docx`, `pptxgenjs` 필요). 다시 만들면 직접 고친 내용이 덮어써지므로, 내용을 고친 뒤에는 Word·PowerPoint 파일을 직접 편집한다.

```bash
cd grokking/report && node build_report.js
```

```bash
cd grokking/poster && node build_poster.js
```
