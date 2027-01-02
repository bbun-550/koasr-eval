# M1 Pro 네 모델 추론 효율

3.4에 고정한 세 split의 100발화와 워밍업 3발화를 그대로 사용했다. 모든 모델은 같은 회차에 같은 PCM을 같은 순서로 처리했다. 12개 파일럿을 검증하고 split별 4회씩 새 프로세스 48개에서 총 4,800건을 측정했다. 전사 해시와 입력 길이는 정식 정확도 평가 및 3.4 측정 표본과 대조했다.

Whisper small·medium은 mlx-whisper FP16, Qwen3-ASR-0.6B와 Cohere Transcribe 2 Nano는 mlx-audio BF16이다. Cohere는 verbatim 모드다. 모델별 로컬 가중치, 디코딩 설정, 런타임 패키지를 정식 실행과 일치시켰다. 배치·동시 실행 1, AC 전원, 저전력 모드 해제, 워밍업 후 Metal 동기화를 적용했다.

RTF는 회차별 총 추론 초 / 총 음성 초, 지연은 메모리 내 PCM 입력부터 최종 텍스트 반환 후 GPU 동기화까지다. 표는 회차별 지표의 중앙값이다. MLX 피크는 가중치를 포함한 본 측정 구간의 최대 활성 할당량, 최대 RSS는 로딩과 워밍업을 포함한 프로세스 생애 피크다. CSV의 범위는 실측 반복 범위다.

### eval-clean

| 모델 | RTF | RTF / medium | 지연 p50 / p95 (ms) | MLX 피크 (GiB) | 최대 RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| small | 0.0678 | 0.34 | 190 / 325 | 1.352 | 0.841 |
| medium | 0.1973 | 1.00 | 545 / 873 | 2.068 | 1.916 |
| qwen | 0.0804 | 0.41 | 183 / 603 | 2.353 | 1.652 |
| cohere | 0.0239 | 0.12 | 60 / 157 | 0.939 | 1.013 |

[절대값·배율·관측 범위](eval-clean.csv)

### eval-other

| 모델 | RTF | RTF / medium | 지연 p50 / p95 (ms) | MLX 피크 (GiB) | 최대 RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| small | 0.0529 | 0.36 | 217 / 360 | 1.353 | 0.851 |
| medium | 0.1457 | 1.00 | 602 / 933 | 2.069 | 1.901 |
| qwen | 0.0713 | 0.49 | 262 / 692 | 2.383 | 1.662 |
| cohere | 0.0204 | 0.14 | 80 / 172 | 0.954 | 1.027 |

[절대값·배율·관측 범위](eval-other.csv)

### zeroth-test

| 모델 | RTF | RTF / medium | 지연 p50 / p95 (ms) | MLX 피크 (GiB) | 최대 RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| small | 0.0319 | 0.37 | 291 / 421 | 1.353 | 0.870 |
| medium | 0.0854 | 1.00 | 779 / 1094 | 2.069 | 1.918 |
| qwen | 0.0532 | 0.62 | 470 / 830 | 2.458 | 1.687 |
| cohere | 0.0151 | 0.18 | 134 / 217 | 0.976 | 1.061 |

[절대값·배율·관측 범위](zeroth-test.csv)

## 검증 및 재현

- [회차별 원 단위 집계](rounds.csv) · [Whisper 이전 3.4 대비 변화](whisper-history.csv) · [같은 설정의 정식 정확도](../four-models/README.md)
- 회차별 실행 순서는 small–medium–Cohere–Qwen, medium–Qwen–small–Cohere, Qwen–Cohere–medium–small, Cohere–small–Qwen–medium이다.
- 이전 세 비교 CSV의 바이트 일치를 확인했다. 새 실행에서도 12개 조합의 표본·순서·전사 해시 및 모든 절대값·배율을 별도로 검산했다.
- 저장소 루트에서 아래 예와 같이 실행한다. WHISPER_PY와 ASR_PY는 각 정식 환경의 Python 경로다. 출력은 새 로컬 디렉터리를 지정한다.

```sh
caffeinate -i env HF_HUB_OFFLINE=1 PYTHONPATH=src "$WHISPER_PY" \
  scripts/analysis/benchmark_efficiency.py --assets "$PWD" --data-root ../koasr-data \
  --baseline outputs/runs/wbs-3.4-efficiency-001 --asr-python "$ASR_PY" \
  --output outputs/runs/four-model-efficiency-new
```
