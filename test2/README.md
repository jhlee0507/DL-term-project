# 딥러닝 텀프로젝트 (시험 진행본 2)

주제 「RNN vs. LSTM vs. GRU: 누가 더 오래 기억할까?」를 골라 주제 선정부터 최종 보고서까지 전 과정을 진행한 결과물이다.
첫 스텝에 본 기호 하나를 N스텝 뒤에 맞히는 과제를 만들어, 간격 N이 길어질 때 세 모델이 어디까지 풀 수 있는지와
그 한계가 구조에서 오는지 초기화에서 오는지를 측정했다. `test` 폴더(Grokking)와는 별개의 프로젝트다.

> **주의.** 이 폴더의 코드, 실험, 문서는 모두 AI(Claude Code)가 작성하고 실행했다.
> 과제 규정 6번은 실험을 직접 돌리고 결과 분석과 결론을 자기 말로 쓰도록 정하고 있으므로,
> 제출하려면 실험을 직접 다시 돌리고 본문을 직접 다시 써야 한다. 사용 기록은 최종 보고서 부록 A에 있다.

## 단계별 제출물

| 단계 | 기한 | 파일 |
|---|---|---|
| 제안서 (1쪽) | 11/20 | `1_proposal/proposal.pdf` |
| 중간점검 (1쪽) | 12/2 | `2_midterm/midterm_report.pdf` |
| 포스터 (16:9, 1장) | 12/14 | `3_poster/poster.pdf` |
| 최종 보고서 (본문 6쪽 + 부록 2쪽) | 12/23 | `4_final_report/final_report.pdf` |
| 코드 | 12/23 | `code/` |

각 PDF 옆의 `.html`이 원본이다. 이름과 학번 칸은 비워 두었다.
중간점검은 첫 실험 묶음(120회)만 끝난 시점의 내용이고, 그 시점의 그림은 `2_midterm/figs/`에 따로 보관했다.

## 주요 결과

seed 5개 중 과제를 푼(평가 정확도 99% 이상) 횟수, 빈칸 채움, PyTorch 기본 초기화.

| 간격 N | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|
| RNN (기준) | 5 | 4 | 4 | 3 | 3 | 1 |
| RNN, 은닉 128 | 5 | 5 | 5 | 5 | 3 | 1 |
| LSTM | 5 | 5 | 3 | 0 | 0 | 0 |
| GRU | 5 | 5 | 5 | 5 | 0 | 0 |

- 기본 초기화에서는 LSTM이 가장 먼저 실패한다. RNN은 가장 긴 간격까지 풀지만 seed에 따라 결과가 흔들린다.
- 학습 전 기울기는 세 모델 모두 지수적으로 소실된다. 한 스텝 과거로 갈 때 RNN 0.57배, LSTM·GRU 0.64배.
- 채움 입력을 무작위 기호로 바꾸면 세 모델 모두 간격 10까지만 5번 다 풀고, 30 이상은 한 번도 풀지 못한다.
- LSTM의 forget gate 편향만 4로 바꾸면 간격 100을 5번 모두 푼다(기본값은 간격 30부터 0번).
- 간격 30에서 학습 도중을 추적하면, GRU의 update gate 평균은 0.50에서 0.7 이상으로 오르고 LSTM의 forget gate 평균은 0.50에서 0.41로 내려간다.

전체 수치는 `results/summary_conditions.csv`에 있다.

## 폴더 구성

```
code/
  memory_task.py       데이터 생성, 모델, 학습 1회 (train_run), 기울기 측정
  run_experiments.py   전체 실험 305회 실행 (병렬, 이어서 실행 가능)
  analyze.py           결과를 표로 정리
  plots.py             그림 7개 생성
  requirements.txt
results/
  runs/                학습 1회당 JSON 1개 (설정, 측정값, 학습 곡선)
  summary_runs.csv     학습별 요약
  summary_conditions.csv  조건별 요약 (seed 합산)
figures/               보고서에 쓴 그림
docs/                  PDF 변환 스크립트와 공통 스타일
```

## 다시 실행하는 방법

```bash
pip install -r code/requirements.txt
```

```bash
cd code && python memory_task.py --model gru --gap 30
```

위 명령은 학습 1회를 돌리며 정확도를 출력한다. `--filler noise`, `--forget-bias 2` 같은 옵션이 있다.
전체 실험은 아래 순서로 실행한다.

```bash
cd code && python run_experiments.py && python analyze.py && python plots.py
```

전체 실험은 CPU 4코어에서 약 1시간 반이 걸렸다(누적 약 5.2 CPU-시간). GPU는 쓰지 않았다.
이미 결과 파일이 있는 학습은 건너뛰므로, 처음부터 다시 돌리려면 `results/runs/`를 비운다.

PDF는 Node.js와 Playwright(Chromium), 한글 글꼴(Noto Sans CJK KR)이 있는 환경에서 다음으로 만든다.

```bash
cd docs && node build_pdfs.js
```

## 확인하지 못한 것

- 참고 자료 5편의 서지 정보는 실험 환경에서 arXiv에 접속할 수 없어 온라인으로 대조하지 못했다.
- GPU(Colab)에서는 실행해 보지 않았다. 코드는 CPU 기준으로만 검증했다.
- LSTM의 forget gate가 학습 중에 왜 내려가는지는 밝히지 못했다(최종 보고서 5.5, 5.6).
