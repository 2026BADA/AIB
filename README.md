# AIB Security

2026 BADA 인공지능 부서 1팀의 AIB Security 프로젝트입니다. 목표는
`LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct`를 기반으로 한국어 스미싱 문자 탐지
챗봇을 만드는 것입니다.

이 저장소의 현재 우선순위는 모델 학습이 아니라, 데이터 라벨을 확인하고
재현 가능한 전처리/학습 파이프라인을 만드는 것입니다.

## 현재 상태

- EXAONE-3.5-7.8B-Instruct 모델 로드 및 한국어/영어 추론 테스트 완료
- Runpod A40 환경에서 모델 로드 검증 완료
- 스미싱/정상 문자 데이터와 URL 보조 데이터 업로드 완료
- 다음 단계: 데이터 라벨 감사, 전처리, instruction 데이터 생성

## 저장소 구성

```text
.
├── AIB.ipynb
├── markdown.txt
└── datasets/
    ├── KOR_phishing_data_raw.csv
    ├── lgaidataset.csv
    ├── SMSSmishCollection.txt
    ├── top-1m.csv
    ├── 과학기술정보통신부_통신 빅데이터플랫폼_불법 스팸 URL 데이터셋.csv
    └── 한국인터넷진흥원_피싱사이트 URL_20231231.csv
```

## 데이터 역할

| 파일 | 용도 |
| --- | --- |
| `KOR_phishing_data_raw.csv` | 한국어 피싱/정상 문자 학습 후보 |
| `lgaidataset.csv` | 한국어 문자 분류 학습 후보 |
| `SMSSmishCollection.txt` | 영어 SMS smishing 보조 데이터 |
| `top-1m.csv` | 정상 도메인 참고 데이터 |
| 불법 스팸 URL 데이터셋 | URL 위험 신호 룩업 테이블 |
| KISA 피싱사이트 URL | URL 위험 신호 룩업 테이블 |

중요: `class` 값의 의미를 추측해서 학습에 사용하지 마세요. 먼저 표본을 확인하고
라벨 매핑을 문서화해야 합니다.

## 권장 실행 순서

### 1. 데이터 라벨 감사

각 데이터셋의 행 수, 컬럼, 라벨 분포, 표본을 확인합니다.

```bash
python scripts/audit_datasets.py
```

아직 스크립트가 없다면 먼저 다음 항목을 출력하는 감사 스크립트를 작성합니다.

- 전체 행 수
- 컬럼명과 dtype
- 라벨별 개수
- 라벨별 마스킹된 표본
- URL 포함 비율
- 중복/결측치

### 2. 라벨 매핑 확정

감사 결과를 바탕으로 라벨 의미를 명시합니다.

예시:

```yaml
KOR_phishing_data_raw:
  "0": normal
  "1": phishing
lgaidataset:
  "1": unresolved
  "2": unresolved
  "3": unresolved
SMSSmishCollection:
  ham: normal
  smish: phishing
```

`unresolved` 라벨이 남아 있으면 학습을 시작하지 않습니다.

### 3. 전처리

원본 메시지를 그대로 로그나 결과 파일에 남기지 않도록 개인정보를 마스킹합니다.

마스킹 대상:

- 전화번호
- 이메일
- 주민등록번호 형태
- 카드번호 형태
- 계좌번호로 보이는 긴 숫자열
- URL

### 4. Instruction 데이터 생성

파인튜닝 데이터는 다음 구조로 변환합니다.

```json
{
  "instruction": "다음 문자 메시지가 스미싱인지 판단하고, 위험도와 대응 방법을 쉽게 설명하세요.",
  "input": "마스킹된 문자 메시지",
  "output": "판정: 위험\n이유: ...\n대응 방법: ..."
}
```

출력 라벨은 우선 다음 3단계로 단순화합니다.

- `위험`: 피싱/스미싱 가능성이 높음
- `주의`: 광고, 의심 URL, 불명확한 발신자 등 주의 필요
- `안전`: 특별한 위험 신호 없음

### 5. Smoke training

전체 학습 전, 100~500개 샘플로 짧게 학습이 도는지 확인합니다.

확인할 것:

- CUDA 사용 여부
- VRAM 사용량
- loss가 NaN이 아닌지
- checkpoint 저장 여부
- inference 스크립트가 LoRA adapter를 불러오는지

### 6. 본 학습

Smoke training이 통과한 뒤 전체 데이터로 QLoRA 학습을 실행합니다.

### 7. 평가

accuracy만 보지 말고 다음 지표를 우선합니다.

- 스미싱 recall
- 정상 메시지 false positive rate
- confusion matrix
- URL 포함 메시지에서의 탐지율
- 어르신이 이해하기 쉬운 응답 품질

## Runpod 환경

권장 GPU:

- NVIDIA A40
- VRAM 48GB

검증된 기본 컨테이너:

```text
runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404
```

설치 전 Hugging Face transfer 옵션을 끕니다.

```python
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
```

## 검증된 라이브러리 조합

EXAONE 커스텀 코드와 QLoRA 파이프라인 충돌을 피하기 위해 버전을 고정합니다.

```bash
pip install -q \
  "transformers==4.43.1" \
  "tokenizers<0.20" \
  "trl==0.9.6" \
  "peft==0.12.0" \
  "bitsandbytes==0.43.3" \
  "accelerate==0.33.0" \
  "datasets==2.21.0" \
  wandb \
  huggingface_hub

pip check
```

`pip install -U`로 업그레이드하지 마세요. EXAONE remote code와 `transformers`,
`trl`, `peft` 버전이 어긋나면 모델 로드 오류가 다시 발생할 수 있습니다.

## 모델 로드

EXAONE 모델은 `revision`을 고정해서 로드합니다.

```python
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

model_name = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
commit = "0ff6b5ec7c13b049b253a16a889aa269e6b79a94"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    revision=commit,
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    device_map="auto",
    revision=commit,
)
```

## 권장 파인튜닝 방법

우선은 AIB Core와 AIB Security를 분리해서 두 번 학습하지 말고,
스미싱 탐지용 단일 LoRA adapter를 먼저 완성합니다.

권장 설정:

```text
base_model: LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct
revision: 0ff6b5ec7c13b049b253a16a889aa269e6b79a94
method: 4-bit QLoRA
quantization: NF4
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
max_seq_length: 1024
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
effective_batch_size: 16
epochs: 2~3
learning_rate: 1e-4
bf16: true
```

## URL 처리 원칙

URL 데이터는 모델 학습 문장으로 무작정 섞지 않습니다. 추론 시 입력 문자에서 URL을
추출하고, KISA/불법 URL 룩업 테이블과 대조한 결과를 모델 판단과 함께 결합합니다.

악성 URL 후보에 직접 네트워크 요청을 보내지 않습니다.

## 보안 및 개인정보 원칙

- 원본 데이터는 `datasets/`에만 둡니다.
- 전처리 결과에는 개인정보를 마스킹합니다.
- 보고서에는 원문 전화번호, 계좌번호, 이메일, URL을 남기지 않습니다.
- 모델 출력은 법적 판단이 아니라 보조 판단으로 안내합니다.
- 의심 링크 클릭, 앱 설치, 송금, 개인정보 입력을 권장하지 않습니다.

## 다음 작업

1. `scripts/audit_datasets.py` 작성
2. `config/label_mapping.yaml` 작성
3. `scripts/build_instruction_dataset.py` 작성
4. 100~500개 샘플 smoke training
5. 전체 QLoRA 학습
6. 평가 리포트와 Gradio 데모 작성
