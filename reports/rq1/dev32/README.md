# 고정 개발 32발화 ASR 비교

M1 Pro 32 GiB, macOS 26.5.1에서 Qwen3-ASR-0.6B와 Cohere Transcribe 2 Nano를 MLX Metal BF16으로 실행했다. Whisper small·medium은 WBS 3.1·3.2에서 동일 장비로 생성한 FP16 예측을 재채점했다. 한국어 단일 발화 전사이며 Cohere는 verbatim 모드다. [집계 CSV](comparison.csv)에 모델 리비전, manifest 해시, S/D/I/N과 반올림 전 오류율(%)을 기록했다.

| 개발 표본 | 모델 | P1 WER (%) | P2 CER (%) | P3 CER (%) |
|---|---|---:|---:|---:|
| KsponSpeech dev | Whisper small | 34.85 | 18.36 | 20.26 |
| | Whisper medium | 33.33 | 14.49 | 15.69 |
| | Qwen3-ASR | 34.85 | 13.53 | 15.69 |
| | Cohere Nano | 31.82 | 14.01 | 16.99 |
| Zeroth-Korean train | Whisper small | 30.48 | 9.08 | 7.23 |
| | Whisper medium | 22.99 | 6.23 | 4.23 |
| | Qwen3-ASR | 19.79 | 3.66 | 1.76 |
| | Cohere Nano | 17.11 | 4.06 | 2.65 |

각 split에 16개 입력을 사용했다. 공식 정규화 v0.3-pilot의 정답 기준 Primary에는 KsponSpeech 12개와 Zeroth 16개가 포함됐다. P1은 어절, P2는 공백 포함 문자, P3는 공백 제외 문자 기준이며 각 split 안에서 편집 수를 합산한 뒤 정답 단위 수로 나눴다. 목적은 개발 표본에서 어댑터와 채점의 상호운용성을 확인하는 것이다.

## 검증과 재현

- 기존 네 Whisper 실행과 신규 네 실행에 대해 split별 manifest 바이트, 발화 ID, 예측 길이, 정답과 PCM 해시를 연결했다. 추론 시 원본과 디코딩 PCM도 검증했다. 신규 모델 모두 32개씩 비어 있지 않은 전사를 반환했고, 반복 실행의 64개 원문 출력이 일치했다.
- [Cohere MLX 변환본](https://huggingface.co/orangepark/cohere-transcribe-2.0-nano-mlx-bf16)의 [공식 원본](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8)을 Transformers 5.27.1, PyTorch 2.16.0 MPS BF16으로 별도 실행했다. 동일 PCM에서 원문 일치는 KsponSpeech 15/16, Zeroth 16/16이었다. 다른 한 발화는 정답 기준 Primary 제외 건으로 위 표에 영향을 주지 않았다.
- 신규 어댑터 실행 커밋은 `596c9cb917de24a641aab85eea68dba44d7bc7df`이다. 로컬 격리 환경에 Python 3.12.12, mlx-audio 0.6.13, mlx 0.33.0, transformers 5.27.1, numpy 2.6.0과 프로젝트의 data extra를 설치한다. 저장소의 모델 설정이 고정한 snapshot을 준비한다.
- `koasr-eval prepare`에 기존 `configs/experiments/rq1/{kspon-dev,zeroth-train}-smoke.yaml`, `--model-config configs/models/asr/{qwen,cohere}.yaml`, `--development-manifest outputs/data-prep/p1-exp-001-run-001.jsonl`을 지정한다. 각 조합을 새 run 디렉터리에 준비하고 `koasr-eval predict --run-dir RUN --model-dir SNAPSHOT`으로 추론한다. 두 명령 모두 기존 데이터 루트를 사용한다.
- 아래 명령은 저장된 여덟 run의 manifest·설정·예측을 검증하고 기존 채점 로직으로 개발 표본 CSV를 만든다. 입력 파일과 기존 결과를 보존하기 위해 새 CSV 경로를 지정한다.

```sh
python scripts/analysis/compare_development.py --csv /tmp/dev32-recomputed.csv \
  outputs/runs/wbs-3.1-mlx-small-*-001 outputs/runs/wbs-3.2-mlx-medium-*-001 \
  outputs/runs/dev32-qwen-*-002 outputs/runs/dev32-cohere-*-002
```
