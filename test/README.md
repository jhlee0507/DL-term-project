# 딥러닝 텀프로젝트 (시험 진행본)

주제 「Grokking: Why? When?」을 골라 주제 선정부터 최종 보고서까지 전 과정을 진행한 결과물이다.
2층 MLP에 `(a+b) mod 97`을 학습시켜, 학습 데이터를 다 외운 시점과 test 정확도가 오르는 시점 사이의 지연이
weight decay와 학습 데이터 양에 따라 어떻게 달라지는지 측정했다.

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

## 주요 결과

- weight decay 0(기준)은 150,000스텝을 학습해도 test 정확도가 21%에 머문다.
- weight decay 0.1~2에서는 클수록 지연이 줄어든다(28,660 → 3,570스텝). 5에서는 다시 느려지고, 10에서는 60,000스텝 안에 일반화되지 않는다.
- 학습 데이터 비율을 30%에서 80%로 늘리면 일반화 시점이 22,300에서 940스텝으로 당겨진다. 20%에서는 일반화되지 않는다.
- 일반화가 진행되는 동안 가중치 노름은 거의 변하지 않고, 첫 층 가중치가 주기 함수 형태로 바뀐다.
- weight decay를 암기가 끝난 1,000스텝부터 켜도 일반화 시점이 같다. 1,000스텝에 끄면 test 41~56%에서 멈춘다.

스텝 수는 seed 3개의 중앙값이다. 전체 수치는 `results/summary_conditions.csv`에 있다.

## 폴더 구성

```
code/
  grokking.py          데이터 생성, 모델, 학습 1회 (train_run)
  run_experiments.py   전체 실험 50회 실행 (병렬, 이어서 실행 가능)
  analyze.py           결과를 표로 정리
  plots.py             그림 9개 생성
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
cd code && python grokking.py --wd 1 --frac 0.5
```

위 명령은 학습 1회를 돌리며 곡선을 출력한다. 전체 실험은 아래 순서로 실행한다.

```bash
cd code && python run_experiments.py && python analyze.py && python plots.py
```

전체 실험은 CPU 4코어에서 약 2시간이 걸렸다(누적 약 8 CPU-시간). GPU는 쓰지 않았다.
이미 결과 파일이 있는 학습은 건너뛰므로, 처음부터 다시 돌리려면 `results/runs/`를 비운다.

PDF는 Node.js와 Playwright(Chromium), 한글 글꼴(Noto Sans CJK KR)이 있는 환경에서 다음으로 만든다.

```bash
cd docs && node build_pdfs.js
```

## 확인하지 못한 것

- 참고 자료 4편의 서지 정보는 실험 환경에서 arXiv에 접속할 수 없어 온라인으로 대조하지 못했다.
- GPU(Colab)에서는 실행해 보지 않았다. 코드는 CPU 기준으로만 검증했다.
