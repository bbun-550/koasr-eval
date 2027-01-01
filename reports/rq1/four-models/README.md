# 한국어 ASR 네 모델 정식 평가

M1 Pro 32 GiB에서 한국어 단일 발화 전사를 평가했다. small·medium은 3.3 Whisper FP16 공식 보고서를 재사용했다. qwen은 Qwen3-ASR-0.6B, cohere는 Cohere Transcribe 2 Nano이며 두 모델은 개발 파일럿의 MLX BF16 가중치·디코딩 설정을 고정했다. Cohere는 verbatim 모드다. KsponSpeech 두 split은 주 평가, Zeroth-Korean test는 외부 검증이다.

P1은 어절 WER, P2는 공백 포함 CER, P3는 공백 제외 CER이다. Primary는 정답 전사로 정하고 split별 corpus-Micro 오류율을 보고한다. 차이는 A − B(%p)이며 양수는 B의 오류율이 낮음을 뜻한다. 사전 지정 주 비교는 Whisper medium 대비 두 신규 모델의 P1이다.

### eval-clean · Primary 2945/3000

| 모델 | P1 WER (%) | P2 CER (%) | P3 CER (%) |
|---|---:|---:|---:|
| small | 34.581 | 21.070 | 21.488 |
| medium | 29.130 | 19.948 | 21.073 |
| qwen | 27.998 | 11.775 | 11.747 |
| cohere | 25.228 | 10.949 | 10.960 |

medium − qwen **+1.132%p** [-0.041, +2.694] · medium − cohere **+3.902%p** [+2.804, +5.407]. [집계](eval-clean/models.csv) · [6쌍의 구간](eval-clean/contrasts.csv)

### eval-other · Primary 2915/3000

| 모델 | P1 WER (%) | P2 CER (%) | P3 CER (%) |
|---|---:|---:|---:|
| small | 34.931 | 16.098 | 15.444 |
| medium | 30.960 | 13.875 | 12.780 |
| qwen | 31.981 | 12.321 | 11.932 |
| cohere | 27.943 | 10.578 | 10.024 |

medium − qwen **-1.021%p** [-1.970, +0.084] · medium − cohere **+3.017%p** [+2.134, +4.055]. [집계](eval-other/models.csv) · [6쌍의 구간](eval-other/contrasts.csv)

### zeroth-test · Primary 457/457

| 모델 | P1 WER (%) | P2 CER (%) | P3 CER (%) |
|---|---:|---:|---:|
| small | 33.564 | 11.483 | 10.390 |
| medium | 27.029 | 8.900 | 7.673 |
| qwen | 25.222 | 6.670 | 4.931 |
| cohere | 23.204 | 6.811 | 5.096 |

medium − qwen **+1.807%p** [+0.614, +2.719] · medium − cohere **+3.825%p** [+1.930, +5.186]. [집계](zeroth-test/models.csv) · [6쌍의 구간](zeroth-test/contrasts.csv)

## 검증과 해석

신규 예측 12,914건이 모두 정상 반환됐다. Cohere eval_clean의 빈 전사 2건도 Primary에 포함했고, P1에서 정답 어절 2개와 1개를 각각 삭제 오류로 채점했다. 별도로 발화별 점수에서 같은 재표집을 가중합으로 다시 계산해 세 split의 구간 72개(P1/P2/P3 및 Γ)를 검증했다.

새 추론을 시작하기 전에 3.3의 기존 두 모델로 세 split의 P1/P2/P3 점수와 차이, Γ 및 95% 구간을 재현했다. 12개 보고서의 입력 파일 SHA-256, 같은 split 내 manifest·발화 ID·포함 여부·제외 사유·정답 분모를 대조했다. 소스 커밋이 다른 두 실행 사이에서 채점·텍스트 정규화·프로토콜 구현은 동일했다. 각 집계표는 보고서 SHA-256과 모델 리비전을 포함한다.

모든 쌍에 동일한 정렬 순서와 시드 20261208을 사용해 5,000회 재표집했다. 선형 보간 2.5·97.5 분위수를 보고한다. KsponSpeech는 발화 독립성을 가정하고 Zeroth는 검증된 10개 화자 단위로 재표집했다. CI는 개별 비교의 구간이며 다중비교 보정은 적용하지 않았다. P2-P3 행은 P2 모델 격차에서 P3 모델 격차를 뺀 Γ다. 이번 실행 범위는 정확도이며 RTF·지연·메모리는 별도 반복 실험 대상이다.

## 재생성

저장소 루트에서 아래와 같이 한 split의 공식 채점 디렉터리를 전달한다. Zeroth test는 고정된 화자 매핑을 위해 추가로 `--speaker-parquet`에 원본 test shard를 지정한다.

```sh
R=outputs/runs
python scripts/analysis/compare_four.py \
  --small "$R/wbs-3.3-eval-clean-small-002/score-001" \
  --medium "$R/wbs-3.3-eval-clean-medium-002/score-001" \
  --qwen "$R/formal-eval-clean-qwen-001/score-001" \
  --cohere "$R/formal-eval-clean-cohere-001/score-001" \
  --original "$R/wbs-3.3-compare-eval-clean" --out /tmp/koasr-four-clean
```
