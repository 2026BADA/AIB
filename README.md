# 에이브 (AIB)

북일고등학교 프로그래밍 동아리 BADA 인공지능 부서가 LG AI Research의 EXAONE-3.5-7.8B-Instruct를 파인 튜닝해 만든 한국어 인공지능 모델이다. 하나의 **기본 모델(AIB basic)** 위에 기능별 **플러그인**(LoRA 어댑터)을 병합하지 않고 붙여, 필요한 기능만 켜고 끄며 쓴다.

| 문서 | 내용 |
|---|---|
| [Model Card: AIB 1.1 (basic)](#model-card-aib-11-basic) | 기본 모델. 자료 요약, 자료 기반 질의응답, 일반 대화 |
| Model Card: Secure 플러그인 | 스미싱 문자 판정 플러그인 (작성 예정) |

---

# Model Card: AIB 1.1 (basic)

**만든 곳:** 북일고등학교 프로그래밍 동아리 BADA 인공지능 부서

**자료:**

* [GitHub 리포지터리](https://github.com/2026BADA/AIB)
* [허깅페이스 조직 BADA](https://huggingface.co/BADA-AI) (저장소는 private)
* [베이스 모델: EXAONE-3.5-7.8B-Instruct](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct)
* [EXAONE 3.5 기술 보고서](https://arxiv.org/abs/2412.04862)

> **[상태]** 2026-12-15 기준 AIB 1.1은 **학습 전**이다. 학습 데이터와 학습·평가 코드는 준비되었고, 학습과 평가는 Runpod에서 진행한다. 아래 학습 설정은 계획값이며, 평가 결과는 측정 후 채운다. 허브의 `BADA-AI/AIB-1.1-7.8B`는 업로드 후에 생긴다.

## 이용 조건

* 모델 가중치는 베이스 모델의 **EXAONE AI Model License Agreement 1.1 - NC**를 따른다. 상업적 이용은 허용되지 않으며, 연구·교육 목적으로만 쓴다. 공개 전환이나 재배포 전에는 라이선스 원문을 확인한다.
* 학습 데이터는 각 출처의 이용 조건을 따른다. AI Hub 데이터는 재배포하지 않는다.
* 코드의 라이선스는 아직 정하지 않았다(`LICENSE` 파일 없음).
* 모델의 출력은 사실과 다를 수 있다. 출력과 그 활용에 대한 책임은 사용자에게 있다.
* 별도 합의가 없는 한 모델과 코드는 "있는 그대로" 제공되며, 어떤 보증도 하지 않는다.

## 모델 정보

AIB 1.1은 EXAONE-3.5-7.8B-Instruct에 자료 요약, 자료 기반 질의응답, 일반 대화를 추가 학습한 7.8B 파라미터 한국어 모델이다. 학습한 LoRA 어댑터를 베이스에 병합한 **완성 모델**이라 단독으로 쓸 수 있고, 모든 플러그인은 이 모델 위에 붙인다.

| 버전 | 시기 | 변경 |
|---|---|---|
| AIB 1.0 | 2026-08 | 최초 학습 (당시 이름 AIB-Core) |
| AIB 1.1 | 2026-12 | 학습 방식과 데이터 결함 수정, 정체성 시스템 프롬프트 도입, 조건 부합성 판정 과제 제외 |

### 구성 요소

1. **베이스 모델:** EXAONE-3.5-7.8B-Instruct. 커스텀 모델링 코드(`trust_remote_code`)를 쓰므로 허브 커밋 `0ff6b5ec`로 고정해 읽는다.
2. **LoRA 어댑터:** r=16, alpha=32, dropout=0.05. 대상 모듈은 `q_proj, k_proj, v_proj, out_proj, c_fc_0, c_fc_1, c_proj`이고, 학습 파라미터는 41,943,040개다.
3. **병합:** 4bit 양자화 베이스에서 학습한 어댑터를 bf16 베이스에 병합해 `AIB-1.1-7.8B`로 저장한다. 학습 원본 어댑터는 `AIB-1.1-7.8B-LoRA`로 따로 둔다.
4. **플러그인:** 기능별 LoRA 어댑터(약 170MB)다. 기본 모델과 합치지 않고 실행할 때 얹으므로, 기본 모델 하나로 여러 기능을 바꿔 쓸 수 있다. 플러그인은 학습에 쓴 기본 모델 버전에서만 동작한다. 예: `AIB-1.1-Secure-LoRA`는 AIB 1.1 전용이다.

### 입력과 출력

* **입력:** EXAONE 채팅 템플릿을 쓴다. 시스템 프롬프트는 아래 문장으로 고정이다. 학습, 평가, 배포가 모두 `aib/prompts.py`의 `BASIC_SYSTEM`을 쓴다.
  > 당신은 에이브(AIB)입니다. 북일고등학교 프로그래밍 동아리 BADA의 인공지능 부서가 LG AI Research의 EXAONE-3.5-7.8B-Instruct를 기반으로 파인 튜닝한 인공지능 모델입니다.
* **사용자 발화:** 지시문이고, 자료가 있으면 빈 줄 하나를 두고 뒤에 붙인다. 학습 때 최대 길이는 2,048토큰이다.
* **출력:** 한국어 텍스트
* **권장 생성 설정:** 탐욕 디코딩(temperature 0), 최대 512토큰. 평가와 채팅 화면의 기본값이 이 설정이다.

## 용도

* **자료 요약:** 신문기사, 사설, 법률 문서 같은 긴 글을 짧게 요약한다.
* **자료 기반 질의응답:** 주어진 지문에서 답을 찾는다.
* **일반 대화:** 일상적인 질문에 답한다.
* **연구·교육:** 파인 튜닝의 효과를 측정하는 실험 대상으로 쓴다.
* **플러그인의 바탕:** 기능별 플러그인을 이 모델 위에서 학습하고 붙여 쓴다.

## 용도 밖 사용

* 상업적 이용
* 의료, 법률, 금융 판단의 근거로 쓰는 일
* 사실 확인 없이 정보의 출처로 쓰는 일
* 개인정보를 입력하거나 처리하는 일

## 편향, 위험, 한계

* **학습량이 작다.** 추가 학습량은 베이스의 사전학습량(약 9T 토큰)에 비해 매우 작다. 베이스가 갖지 않은 지식이 새로 생기지는 않는다.
* **응답이 짧아질 수 있다.** 질의응답 정답(KorQuAD)은 대부분 단어 조각이라, 질문에 짧게 답하는 경향이 생길 수 있다.
* **긴 요약에 약하다.** 요약 정답이 대부분 한 문장이라, 여러 문장이나 항목형 요약은 거의 학습되지 않았다.
* **정체성 응답이 확실하지 않다.** 시스템 프롬프트로 정체성을 알려 주지만, 정체성을 묻는 질문 자체는 학습 데이터에 없다. 시스템 프롬프트 없이 쓰면 EXAONE이라고 답할 수 있다.
* **데이터에 다른 모델의 흔적이 있다.** KoAlpaca 응답 일부에 ChatGPT, OpenAI 언급이 섞여 있다.
* **병합 오차가 있다.** 4bit 베이스에서 학습한 어댑터를 bf16 베이스에 병합해 미세한 오차가 생긴다.
* **조건 부합성 판정은 하지 않는다.** AIB 1.0에서 학습했던 판정 과제는 데이터 결함 때문에 1.1에서 뺐다.

## 장점

* 한국어 자료 요약과 자료 기반 질의응답에 맞춰 학습했다.
* 응답 토큰에만 손실을 걸어, 지시문과 자료를 다시 외우는 대신 답하는 법을 학습했다.
* 플러그인 구조라 기능이 늘어도 기본 모델 하나에 어댑터만 더하면 된다. 4bit로 올리면 T4(16GB)급 GPU에서도 돌아간다.

## 사용법

### 1. 준비

* 허브 저장소가 private이므로 BADA 조직(`BADA-AI`) 구성원의 허깅페이스 토큰이 필요하다. 환경변수 `HF_TOKEN`에 넣는다.
* GPU: bf16은 약 16GB, 4bit는 약 5GB의 GPU 메모리가 필요하다.
* 라이브러리 버전을 반드시 맞춘다. EXAONE 커스텀 코드가 최신 transformers에서 동작하지 않는다.

```bash
pip install "transformers==4.43.1" "tokenizers<0.20" "peft==0.12.0" "accelerate==0.33.0" "bitsandbytes>=0.50.0" torch
```

### 2. 기본 모델만 쓰기

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "BADA-AI/AIB-1.1-7.8B"
SYSTEM = "당신은 에이브(AIB)입니다. ..."   # 위 '입력과 출력'의 시스템 프롬프트 전문

tokenizer = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True,
                                             torch_dtype="bfloat16", device_map="auto")

messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "다음 글을 한 문장으로 요약하세요.\n\n(자료)"},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                       return_tensors="pt").to(model.device)
output = model.generate(inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True))
```

### 3. 플러그인 붙여 쓰기

이 리포지터리를 내려받아 루트에서 실행한다. `aib/` 모듈이 모델 로드, 시스템 프롬프트, 플러그인 전환을 맡는다.

```python
from aib import config, modeling, prompts

repo = config.hub_id(config.BASIC_NAME)                    # BADA-AI/AIB-1.1-7.8B
tokenizer = modeling.load_tokenizer(repo, padding_side="left")
model = modeling.load_model(repo, precision="4bit")        # 또는 "bf16"
model = modeling.attach_plugins(model, {"secure": "BADA-AI/AIB-1.1-Secure-LoRA"})

messages = prompts.build_messages(prompts.BASIC_SYSTEM, "에이브, 자기소개 해 줘.")
with modeling.use_plugin(model, None):                     # None: 플러그인 끄고 기본 모델로
    ...                                                    # model.generate(...)
with modeling.use_plugin(model, "secure"):                 # Secure 플러그인 켜기
    ...                                                    # 시스템 프롬프트는 prompts.PLUGIN_PROMPTS["secure"]["system"]
```

### 4. 채팅 화면으로 쓰기

브라우저에서 대화하는 화면(Gradio)이 `ops/app.py`에 있다. 플러그인을 화면에서 골라 켤 수 있다.

```bash
pip install gradio huggingface_hub     # 1의 라이브러리에 더해
export HF_TOKEN=...                     # BADA 조직 구성원의 토큰
python ops/app.py                       # 실행하면 접속 주소가 출력된다
```

설정은 환경변수로 바꾼다. `AIB_DTYPE=bf16`(원본 정밀도), `AIB_PLUGINS=secure`(쓸 플러그인만). 자세한 옵션은 `ops/app.py` 맨 위 설명에 있다.

## 학습 정보

### 학습 데이터

`dataset/basic/scripts/BasicScript01.py`가 아래 원본에서 만들고, 결과는 `dataset/basic/processed/1.1/`에 있다. 학습과 검증은 원문(지문) 단위로 나누므로, 같은 원문이 양쪽에 들어가지 않는다.

| 과제 | 출처 | 학습 |
|---|---|---|
| 일반 대화 | KoAlpaca v1.0, v1.1 | 15,311 |
| 자료 기반 질의응답 | KorQuAD 1.0 train | 15,298 |
| 자료 요약 | AI Hub 문서요약 (신문기사, 사설, 법률) | 24,258 |
| 합계 | | 54,867 |

검증은 6,133건(대화 1,689, 질의응답 1,702, 요약 2,742)이며, 학습 중 eval_loss는 그중 1,000건으로 계산한다.

### 학습 설정

| 항목 | 값 |
|---|---|
| 방식 | QLoRA (4bit NF4 베이스 + LoRA) |
| 손실 | 응답 토큰에만 건다 (시스템·지시문·자료는 제외) |
| epoch | 1 |
| 최종 어댑터 | 마지막 스텝 |
| 학습률 | 2e-4, cosine 감쇠, warmup 5% |
| 배치 | 2 × 기울기 누적 8 = 실효 16 |
| 최대 길이 | 2,048토큰 (넘는 샘플은 제외) |
| 옵티마이저 | paged_adamw_8bit, gradient checkpointing |

### 하드웨어

Runpod NVIDIA A40 (48GB)

### 소프트웨어

transformers 4.43.1, peft 0.12.0, accelerate 0.33.0, datasets 2.21.0, bitsandbytes 0.50 이상. 정확한 버전은 `ops/train_requirements.txt`에 있다.

## 평가

bf16, 위 시스템 프롬프트, 탐욕 디코딩으로 잰다. 평가셋은 `eval/sets/basic/`에 고정되어 있고(해시는 `eval/sets/manifest.json`), 학습에 쓰지 않은 자료로만 만들었다. 실행은 `eval/EvalScript02.py`로 한다.

| 능력 | 과제 | 평가셋 | 건수 | 지표 |
|---|---|---|---|---|
| 정체성 | identity | 직접 작성한 질문 | 24 | 이름·개발 주체·기반 모델 언급 비율 |
| 정체성 (프롬프트 없이) | identity_noprompt | 같은 질문, 시스템 프롬프트 없이 | 24 | 같은 지표 |
| 자료 기반 질의응답 | qa | KorQuAD 1.0 dev | 1,000 | EM, F1 |
| 요약 | summary | AI Hub valid 분할 | 500 | ROUGE-1/2/L (형태소 단위) |
| 지식 유지 | kmmlu | KMMLU test (45과목 × 20문항, CC BY-ND 4.0) | 900 | 정답률 (과목별 포함) |
| 지시 따르기 | instruct | 규칙으로 생성 (형식·분량·금지어 등 10종 조건) | 150 | 조건을 모두 지킨 비율, 조건별 준수율 |
| 다회전 일관성 | multiturn | 규칙으로 생성 (기억·갱신·누적·규칙 유지) | 100 | 맥락을 지킨 비율 |
| 근거 일치 | grounding | KorQuAD 1.0 dev (qa와 다른 지문) | 300 | 답 있는 질문의 정답률, 답 없는 질문에서 '찾을 수 없다'고 한 비율 |

**결과:** 측정 후 기록한다. 결과 파일은 `results/1.1/eval.json`이다. AIB 1.0의 기존 측정값(`results/1.0 (invalid)/`)은 오류가 있던 평가 코드로 잰 것이라 비교에 쓰지 않는다.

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
