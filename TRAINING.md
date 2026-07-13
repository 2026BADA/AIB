# Fine-Tuning Runbook

이 문서는 현재 리포지토리의 최종 데이터셋으로 한국어 스미싱 판별 모델을
파인튜닝하는 기준 절차입니다. 첫 실행은 QLoRA로 시작하고, 수동 검토 버킷은
학습에서 제외합니다.

## 1. Preflight

학습 전에 데이터셋을 재생성하고 종합 감사를 통과해야 합니다.

```bash
python scripts/prepare_clean_dataset.py
python scripts/finalize_preprocessing.py
python scripts/review_needs_review_samples.py
python scripts/build_final_dataset.py
python scripts/triage_manual_review.py
python scripts/audit_final_dataset.py
```

`final_dataset/reports/comprehensive_audit.md`의 `passed: True`와
`final_dataset/manifest.json`의 `comprehensive_audit_passed: true`를 확인합니다.
감사가 실패하면 학습을 시작하지 않습니다.

## 2. Training Data

첫 학습에는 아래 파일만 사용합니다.

| purpose | file |
| --- | --- |
| training | `final_dataset/sft/train.jsonl` |
| model selection | `final_dataset/sft/validation.jsonl` |
| one-time final evaluation | `final_dataset/sft/test.jsonl` |

`prepared_dataset/`은 추적과 검수용 중간 산출물입니다. `manual_review_required.csv`와
`excluded_from_training.csv`는 첫 학습에 섞지 않습니다. 수동 검토는
`manual_review_triage.csv`와 `review_queues/P0_queue.csv`부터 처리합니다.

각 JSONL 행은 `instruction`, `input`, `output`과 라벨 메타데이터를 포함합니다.
`input`의 URL과 전화번호는 각각 `<URL>`, `<KNOWN_BAD_URL>`, `<PHONE>`으로
마스킹되어 있습니다. 실제 값은 복원하거나 학습 입력에 다시 넣지 않습니다.

## 3. Base Model And Environment

현재 `AIB.ipynb`의 기준 모델은 다음과 같습니다.

```text
LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct
revision: 0ff6b5ec7c13b049b253a16a889aa269e6b79a94
```

NVIDIA GPU와 Linux 또는 WSL 환경을 권장합니다. 기본 패키지는 `torch`,
`transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes`입니다.
GPU·CUDA·PyTorch 조합에 맞는 PyTorch를 먼저 설치한 다음 나머지 패키지를 설치합니다.

## 4. QLoRA Starting Point

처음에는 다음 값을 출발점으로 사용합니다. 실제 GPU 메모리에 맞춰 batch 크기와
gradient accumulation만 조절합니다.

| setting | starting value |
| --- | --- |
| quantization | 4-bit NF4, double quantization |
| compute dtype | BF16 when supported |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| learning rate | 1e-4 |
| epochs | 2 to 3 |
| max sequence length | 512 |
| per-device batch size | 1 to 2 |
| gradient accumulation | 8 to 16 |
| warmup ratio | 0.03 |
| evaluation/save cadence | every 250 optimizer steps |

LoRA 대상 모듈은 모델을 로드한 뒤 실제 이름을 확인해서 지정합니다. EXAONE 계열에서
일반적으로 `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
`down_proj`를 후보로 쓰지만, 존재하지 않는 모듈명을 그대로 넘기면 안 됩니다.

## 5. Chat Formatting

SFT 데이터는 다음 역할 구조로 변환합니다.

```text
system: 당신은 한국어 문자 메시지 보안 분석 도우미입니다. 링크를 열거나 송금하지 않습니다.
user: {instruction}

문자 메시지:
{input}
assistant: {output}
```

가능하면 tokenizer의 `apply_chat_template`을 사용합니다. 학습과 추론에서 같은
템플릿을 써야 하며, assistant 응답 부분만 loss에 포함하도록 설정합니다.

`has_url`, `url_count`, `has_phone`, `phone_count`, `known_bad_url_match`는
JSONL 메타데이터로 보존됩니다. 텍스트 모델 입력에는 이미 `<URL>`과 `<PHONE>`이
들어가므로, 별도 분류 헤드를 만들지 않는 첫 실험에서는 이 값을 채팅 본문에 중복해
넣지 않습니다. 별도 위험 점수 모델을 추가할 때만 보조 특징으로 사용합니다.

## 6. Training Procedure

1. `train.jsonl`만으로 optimizer step을 진행합니다.
2. `validation.jsonl`로 validation loss와 위험 판정 품질을 함께 확인합니다.
3. validation loss가 악화되거나 위험 메시지 재현율이 하락하면 early stopping 또는
   이전 checkpoint를 선택합니다.
4. 선택된 checkpoint는 마지막에 한 번만 `test.jsonl`로 평가합니다.
5. 모델과 adapter, 학습 로그는 `runs/` 또는 `checkpoints/`에 저장합니다. 대형
   가중치는 Git에 커밋하지 않습니다.

## 7. Evaluation Gate

단순 loss만으로 배포를 결정하지 않습니다. 최소한 아래를 함께 확인합니다.

| check | goal |
| --- | --- |
| validation loss | 학습 안정성 확인 |
| phishing recall | 위험 메시지를 안전으로 놓치지 않는지 확인 |
| phishing precision | 정상 메시지를 과도하게 위험으로 보지 않는지 확인 |
| subtype coverage | 배송, 금융, 결제, 인증정보 탈취 등 주요 유형 응답 확인 |
| URL/phone behavior | 원문 값을 요구하거나 복원하지 않는지 확인 |
| benign URL behavior | 근거가 약한 URL은 단정 대신 추가 확인을 권하는지 확인 |

피싱 판정은 `판정: 위험`, 광고성 스팸은 `판정: 주의`, 정상 메시지는 `판정: 안전`을
기준으로 파싱할 수 있습니다. 테스트셋 수치는 모델 선택이 끝난 뒤 한 번만 기록합니다.

## 8. Release Checklist

- 종합 감사가 통과했는가
- validation과 test가 group hash 기준으로 분리됐는가
- 수동 검토 행이 학습에 포함되지 않았는가
- 피싱 샘플에서 URL·전화번호 신호를 삭제하지 않았는가
- 생성 응답 표본에서 링크 클릭, 송금, 개인정보 입력을 권하지 않는가
- 학습 로그에 원문 URL·전화번호·개인정보가 남지 않았는가

학습 실행마다 base model revision, 데이터셋 manifest hash, 하이퍼파라미터, seed,
validation/test 결과를 함께 기록합니다. 이 네 가지가 있어야 재현성과 모델 비교가
가능합니다.
