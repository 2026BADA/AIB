# 에이브 (AIB)

북일고등학교 프로그래밍 동아리 BADA 인공지능 부서가 LG AI Research의 EXAONE-3.5-7.8B-Instruct를 파인 튜닝해 만드는 한국어 인공지능 모델이다. 하나의 **기본 모델(AIB basic)** 위에 기능별 **플러그인**을 병합하여 사용한다.

| 문서 | 내용 |
|---|---|
| [Model Card: AIB 1.1 (basic)](#model-card-aib-11-basic) | 기본 모델. 자료 요약, 자료 기반 질의응답, 일반 대화 |
| [Model Card: Secure 플러그인](#model-card-secure-플러그인) | 스미싱 문자 판정 플러그인 |
| [공통 규범](#공통-규범) | 명칭, 폴더 구조, 실행 순서, 작업 규범 (이 리포지터리로 작업하는 사람용) |

---

# Model Card: AIB 1.1 (basic)

**만든 곳:** 북일고등학교 프로그래밍 동아리 BADA 인공지능 부서

**자료:**

* [GitHub 리포지터리](https://github.com/2026BADA/AIB)
* [허깅페이스 조직 BADA](https://huggingface.co/BADA-AI) (저장소는 private)
* [베이스 모델: EXAONE-3.5-7.8B-Instruct](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct)
* [EXAONE 3.5 기술 보고서](https://arxiv.org/abs/2412.04862)

> **[상태]** 2026-12-15 기준 AIB 1.1은 **학습 전**이다. 데이터 구축과 학습·평가 코드는 준비되었고, 학습과 평가는 Runpod에서 진행할 예정이다. 아래의 학습 설정은 계획값이며, 평가 결과는 측정 후 채운다.

## 이용 조건

* 모델 가중치는 베이스 모델의 **EXAONE AI Model License Agreement 1.1 - NC**를 따른다. 상업적 이용은 허용되지 않으며, 연구·교육 목적으로만 쓴다. 공개 전환이나 재배포 전에는 라이선스 원문을 확인한다.
* 학습 데이터는 각 출처의 이용 조건을 따른다. AI Hub 데이터는 재배포하지 않는다.
* 코드의 라이선스는 아직 정하지 않았다(`LICENSE` 파일 없음).
* 모델의 출력은 사실과 다를 수 있다. 출력과 그 활용에 대한 책임은 사용자에게 있다.

## 모델 정보

AIB 1.1은 EXAONE-3.5-7.8B-Instruct에 요약, 자료 기반 질의응답, 일반 대화를 추가 학습한 7.8B 파라미터 한국어 모델이다. 학습한 LoRA 어댑터를 베이스에 병합한 **완성 모델**이라 단독으로 쓴다. 모든 플러그인은 이 모델 위에 붙인다.

| 버전 | 시기 | 변경 |
|---|---|---|
| AIB 1.0 | 2026-08 | 최초 학습 (당시 이름 AIB-Core) |
| AIB 1.1 | 2026-12 | 학습 방식과 데이터 결함 수정, 정체성 시스템 프롬프트 도입, 판정 과제 제외 |

### 구성 요소

1. **베이스 모델:** EXAONE-3.5-7.8B-Instruct. 커스텀 모델링 코드(`trust_remote_code`)를 쓰므로 허브 커밋 `0ff6b5ec`로 고정해 읽는다.
2. **LoRA 어댑터:** r=16, alpha=32, dropout=0.05. 대상 모듈은 `q_proj, k_proj, v_proj, out_proj, c_fc_0, c_fc_1, c_proj`이고, 학습 파라미터는 41,943,040개다.
3. **병합:** 4bit 양자화 베이스에서 학습한 어댑터를 bf16 베이스에 병합해 `AIB-1.1-7.8B`로 저장한다.

### 입력과 출력

* **입력:** EXAONE 채팅 템플릿을 쓴다. 시스템 프롬프트는 아래 문장으로 고정이다. 학습, 평가, 배포가 모두 `aib/prompts.py`의 같은 문장을 쓴다.
  > 당신은 에이브(AIB)입니다. 북일고등학교 프로그래밍 동아리 BADA의 인공지능 부서가 LG AI Research의 EXAONE-3.5-7.8B-Instruct를 기반으로 파인 튜닝한 인공지능 모델입니다.
* **사용자 발화:** 지시문이고, 자료가 있으면 빈 줄 하나를 두고 뒤에 붙인다. 학습 때 최대 길이는 2,048토큰이다.
* **출력:** 한국어 텍스트
* **권장 생성 설정:** 평가는 탐욕 디코딩(temperature 0)을 쓴다. 채팅 화면의 기본값도 temperature 0, 최대 512토큰이다.

## 용도

* **자료 요약:** 신문기사, 사설, 법률 문서 같은 긴 글을 짧게 요약한다.
* **자료 기반 질의응답:** 주어진 지문에서 답을 찾는다.
* **일반 대화:** 일상적인 질문에 답한다.
* **연구·교육:** 동아리 활동과 소논문에서 파인 튜닝의 효과를 측정하는 실험 대상으로 쓴다.
* **플러그인의 바탕:** 기능별 플러그인을 이 모델 위에서 학습하고 붙여 쓴다.

## 용도 밖 사용

* 상업적 이용
* 의료, 법률, 금융 판단의 근거로 쓰는 일
* 사실 확인 없이 정보의 출처로 쓰는 일
* 개인정보를 입력하거나 처리하는 일

## 편향, 위험, 한계

* **학습 규모가 작다.** 1 epoch 학습량은 응답 토큰과 프롬프트를 합쳐 약 3,800만 토큰으로, 베이스의 사전학습량(약 9T 토큰)의 0.0004% 수준이다. 베이스가 갖지 않은 지식이 새로 생기지는 않는다.
* **응답이 짧아질 수 있다.** 질의응답 정답(KorQuAD)은 중앙값 5자인 단어 조각이다. 그래서 질문에 짧게 답하는 경향이 생길 수 있다.
* **긴 요약에 약하다.** 요약 정답은 대부분 한 문장이다(짧은 요약 23,972건, 중간 161건, 긴 요약 48건). 여러 문장이나 항목형 요약은 학습되지 않았다.
* **정체성 응답이 확실하지 않다.** 시스템 프롬프트로 정체성을 알려 주지만, 정체성을 묻는 질문 자체는 학습 데이터에 없다. 시스템 프롬프트 없이 쓰면 EXAONE이라고 답할 수 있다.
* **데이터에 다른 모델의 흔적이 있다.** KoAlpaca 응답 15건에 ChatGPT, OpenAI 언급이 섞여 있다.
* **병합 오차가 있다.** 4bit 베이스에서 학습한 어댑터를 bf16 베이스에 병합해 미세한 오차가 생긴다.
* **조건 부합성 판정은 하지 않는다.** AIB 1.0에서 학습했던 판정 과제는 데이터 결함 때문에 1.1에서 뺐다.

## 사용법

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "BADA-AI/AIB-1.1-7.8B"
tokenizer = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True,
                                             torch_dtype="bfloat16", device_map="auto")

messages = [
    {"role": "system", "content": "당신은 에이브(AIB)입니다. ..."},   # aib/prompts.py의 BASIC_SYSTEM
    {"role": "user", "content": "다음 글을 한 문장으로 요약하세요.\n\n(자료)"},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                       return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(inputs, max_new_tokens=512)[0][inputs.shape[1]:],
                       skip_special_tokens=True))
```

저장소가 private이므로 BADA 조직(`BADA-AI`) 구성원의 토큰(`HF_TOKEN`)이 필요하다. 리포지터리의 `aib/modeling.py`를 쓰면 4bit 로드와 플러그인 연결까지 한 줄로 할 수 있다([공통 규범 4](#4-플러그인-쓰기와-만들기)).

## 학습 정보

### 학습 데이터

`dataset/basic/scripts/BasicScript01.py`가 아래 원본에서 만든다. 학습과 검증은 원문(지문) 단위로 나누므로, 같은 원문이 양쪽에 들어가지 않는다.

| 과제 | 출처 | 학습 | 검증 |
|---|---|---|---|
| 일반 대화 | KoAlpaca v1.0, v1.1 | 15,281 | — |
| 자료 기반 질의응답 | KorQuAD 1.0 train | 15,359 | — |
| 자료 요약 | AI Hub 문서요약 (신문기사, 사설, 법률) | 24,181 | — |
| 합계 | | 54,821 | 6,179 |

### 학습 설정

| 항목 | 값 |
|---|---|
| 방식 | QLoRA (4bit NF4 베이스 + LoRA) |
| 손실 | 응답 토큰에만 건다 (시스템·지시문·자료는 제외) |
| epoch | 1 |
| 학습률 | 2e-4, cosine 감쇠, warmup 5% |
| 배치 | 2 × 기울기 누적 8 = 실효 16 |
| 최대 길이 | 2,048토큰 (넘는 샘플은 제외) |
| 옵티마이저 | paged_adamw_8bit, gradient checkpointing |

### 하드웨어와 소프트웨어

* **하드웨어:** Runpod NVIDIA A40 (48GB)
* **소프트웨어:** transformers 4.43.1, peft 0.12.0, accelerate 0.33.0, datasets 2.21.0, bitsandbytes 0.50 이상. 정확한 버전은 `ops/train_requirements.txt`에 있다.

## 평가

모든 모델을 같은 조건(bf16, 같은 시스템 프롬프트, 탐욕 디코딩)으로 잰다. 평가셋은 `eval/sets/`에 고정되어 있고, 학습에 쓰지 않은 자료로만 만들었다.

| 과제 | 평가셋 | 건수 | 지표 |
|---|---|---|---|
| 정체성 | 직접 작성한 질문 | 24 | 이름·개발 주체·기반 모델 언급 비율 |
| 질의응답 | KorQuAD 1.0 dev | 1,000 | EM, F1 |
| 요약 | AI Hub valid 분할 | 500 | ROUGE-1/2/L (형태소 단위) |
| 지식 유지 | KMMLU 일부 | 미구축 | 정답률 |

**결과:** 측정 후 기록한다. AIB 1.0의 기존 측정값(`results/`)은 과제 분류와 판정 라벨에 오류가 있던 평가 코드로 잰 것이라 비교에 쓰지 않는다.

## 인용

```bibtex
@misc{bada2026aib,
    title  = {AIB: Korean Assistant Fine-tuned from EXAONE 3.5},
    author = {{BADA, Bugil High School}},
    year   = {2026},
    url    = {https://github.com/2026BADA/AIB}
}

@article{exaone2024v35,
    title   = {EXAONE 3.5: Series of Large Language Models for Real-world Use Cases},
    author  = {{LG AI Research}},
    journal = {arXiv preprint arXiv:2412.04862},
    year    = {2024}
}
```

---

<!-- SECURE_CARD -->

<!-- COMMON_NORMS -->
