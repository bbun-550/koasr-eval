# Whisper small과 medium의 한국어 평가

KsponSpeech의 두 split은 주 평가, Zeroth-Korean test는 외부 검증이다. 각 그림의 패널은 같은 지표에 같은 축 범위를 사용한다.

| 그림 | 벡터 | 이미지 |
|---|---|---|
| Primary WER와 실시간 계수(RTF) | [SVG](wer-rtf.svg) | [PNG](wer-rtf.png) |
| P1·P2·P3와 Γ의 모델 차이 | [SVG](accuracy-intervals.svg) | [PNG](accuracy-intervals.png) |
| RTF와 최종 전사 지연 | [SVG](latency.svg) | [PNG](latency.png) |
| MLX 최대 활성 메모리와 프로세스 최대 RSS | [SVG](memory.svg) | [PNG](memory.png) |

![세 split의 WER와 RTF](wer-rtf.png)

[모델별 집계](models.csv)는 공식 Primary 표본(2,945·2,915·457발화)의 corpus 오류율과 M1 Pro 32 GiB에서 측정한 split별 고정 100발화 × 4회의 효율을 모델 리비전과 manifest 해시로 연결한다. [모델 차이 집계](contrasts.csv)의 A는 small, B는 medium이다. 오류율 단위는 %, 차이와 95% 구간 단위는 %p이다. Γ는 P2 모델 격차에서 P3 모델 격차를 뺀 값이다. KsponSpeech는 발화 독립성을 가정하고 Zeroth는 화자 10명을 단위로 재표집했다.

RTF는 입력 음성 1초당 처리 초다. 지연은 PCM 입력부터 최종 전사 반환 및 GPU 동기화까지 측정했다. MLX 피크는 가중치를 포함한 워밍업 후 활성 할당량이며, 최대 RSS는 로딩·워밍업을 포함한 프로세스 생애 피크다. 모두 회차별 값의 중앙값을 보고하며 RTF 최솟값·최댓값과 메모리 관측 최댓값도 공개한다.

## 재생성

저장소 루트에서 실행한다. Mac 기본 글꼴은 Apple SD Gothic Neo이며, 다른 환경에서는 한글 글꼴 파일을 `--font`로 지정한다.

```sh
uv run --script scripts/analysis/baseline_figures.py
```

3.3·3.4 로컬 원표가 있는 환경에서 `--runs outputs/runs`를 붙이면 공식 보고서 6개와 split별 비교표를 검증하고 CSV도 다시 만든다. 보조 집합 No-numeric·Fluent-only·Clean-text의 수치는 각 `outputs/runs/wbs-3.3-compare-{eval-clean,eval-other,zeroth-test}/comparison.json`의 모델별 `subset_results`에 있다.
