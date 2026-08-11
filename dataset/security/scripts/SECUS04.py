"""
에이브 세큐리티 QLoRA 파인튜닝 스크립트
관련 문서: AIB 개발 마크다운 섹션 1-(1), 6-(1)~(3), 섹션 9 Step 4

실행 위치: Runpod A40 (GPU 필요)
입력: /workspace/AIB-Core-7.8B (CORES05 병합 모델 -- 공통 베이스, 읽기 전용)
      dataset/security/processed/train.jsonl, valid.jsonl
      (dataset.zip 압축 해제 결과. test.jsonl은 최종 평가 전용이라 학습에 쓰지 않는다 -- 섹션 6-(4) 출시 체크리스트)
출력: /workspace/AIB-Security-7.8B-ckpt/ (체크포인트, 볼륨에 영구 저장)
      /workspace/AIB-Security-7.8B-LoRA/ (최종 LoRA 어댑터)

핵심 설계:
    - 병합 코어 모델(CORES05 산출물)을 그대로 두고 4bit로 읽어(read-only), 그 위에
      세큐리티 LoRA를 학습한다 -- 병합 모델을 복제하지 않는다(섹션 1-(1) 보존 원칙,
      CORES05.py 참조). 원본 병합 모델은 향후 에이브 코드 등 다른 파생 모델의
      베이스로도 재사용된다.
    - LoRA 설정은 코어와 공통(섹션 6-(1)), 학습률은 코어 절반(1e-4)으로 낮춰
      코어 능력 소실을 억제한다(섹션 6-(3)).
    - 체크포인트를 볼륨(/workspace)에 저장하여 Pod 재시작 후에도 유지, 중단 시
      마지막 체크포인트에서 자동 재개.

감사 게이트 (섹션 5-(1)):
    comprehensive_audit의 passed: true를 로컬에서 확인한 뒤에만 학습을 시작한다.
    이 확인은 SECUS03.py가 로컬에서 생성하는 dataset/security/interim/reports/
    comprehensive_audit.json에 대한 것으로, interim/은 git으로 추적하지 않아
    Runpod에는 존재하지 않는다(.gitignore 참조). 따라서 이 스크립트는 그 파일을
    Runpod에서 다시 확인하지 않는다 -- 감사 확인은 로컬에서 dataset.zip을 만들기
    전에 사람이 수행하는 절차다. 학습을 실행하기 전 로컬에서 아래를 확인하라.

        cat dataset/security/interim/reports/comprehensive_audit.json

    2026-07-15 기준 알려진 예외: passed: false이나 원인 3건 모두 코드 버그가 아니라
    희귀 피싱 유형(malicious_app_install, investment_loan_scam, gift_card_scam 등)
    표본 부족 때문으로 확인되어 학습을 그대로 진행하기로 했다(README 섹션 5-(1)
    [알려진 예외] 참조). 해당 유형은 평가 신뢰도가 낮다는 점만 인지하고 사용한다.

사용법:
    # 0. (필수 선행) CORES04 -> CORES05로 병합 코어 모델을 먼저 만들어 둔다.

    # 1. 데이터 압축 해제
    cd /workspace/AIB/dataset/security/processed
    unzip -o dataset.zip

    # 2. 학습 실행 (백그라운드 권장)
    cd /workspace/AIB
    export HF_HUB_ENABLE_HF_TRANSFER=0
    mkdir -p /workspace/logs
    nohup python -u dataset/security/scripts/SECUS04.py >> /workspace/logs/security.log 2>&1 &
    tail -f /workspace/logs/security.log

    # -u 와 >> 의 이유는 CORES04.py 사용법 주석 참조(버퍼링으로 인한 로그 유실 방지,
    #   이전 실행 기록 보존).
    # 중단 후 재개: 같은 명령을 다시 실행하면 마지막 체크포인트에서 이어짐
"""

import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import argparse
import json
from pathlib import Path

import torch

# 체크포인트 재개를 위한 torch.load 호환 처리 (섹션 2-(1) 참조).
# 사유와 동작은 CORES04.py의 동일 블록 주석을 참조한다. 이 스크립트도 같은
# transformers 4.43.1 위에서 resume_from_checkpoint를 쓰므로 똑같이 필요하다.
_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat

from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ─────────────────────────────────────────────────────────────────────────────
# 설정 (마크다운 섹션 1-(1), 6-(1), 6-(3))
# ─────────────────────────────────────────────────────────────────────────────
# CORES05.py 산출물. 병합 모델은 여기서 읽기만 하고 복제하지 않는다.
MERGED_DIR = "/workspace/AIB-Core-7.8B"

# 볼륨(영구 저장소)에 저장 -- Pod 재시작 후에도 유지
CKPT_DIR = "/workspace/AIB-Security-7.8B-ckpt"
ADAPTER_DIR = "/workspace/AIB-Security-7.8B-LoRA"

# LoRA 설정 (섹션 6-(1), 코어/세큐리티 공통)
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
# EXAONE의 실제 모듈 이름 (CORES04와 동일, 섹션 6-(1) 참조).
# Llama 계열 이름(o_proj/gate_proj/up_proj/down_proj)을 쓰면 MLP에 어댑터가
# 붙지 않은 채로 조용히 학습되므로, 병합 코어 위에서도 같은 이름을 써야 한다.
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj",
                  "c_fc_0", "c_fc_1", "c_proj"]

# 학습 하이퍼파라미터 (섹션 6-(3))
PER_DEVICE_BATCH = 4
GRAD_ACCUM = 4                # 실질 배치 16
# 당초 3 epoch였으나 코어와 동일한 예산 사유로 2로 낮춘다(섹션 6-(2) 참조).
NUM_EPOCHS = 2
LEARNING_RATE = 1e-4          # 코어(2e-4) 대비 절반 -- 코어 능력 소실 억제
MAX_SEQ_LENGTH = 1024         # 스미싱 문자는 단문이라 코어(2048)보다 짧게
WARMUP_RATIO = 0.05
SEED = 42                     # 재현성 기록용 (섹션 6-(4))

# 학습 중 평가 설정 (섹션 6-(2) [학습 중 평가 비용] 참조, CORES04와 동일 방침)
#   전체 valid(5,027건)를 100스텝마다 돌리면 75회 × 5,027건 = 37만 건을
#   평가에만 쓰게 된다. 주기를 500스텝으로 늘리고 고정 시드 부분집합만 쓴다.
#   최종 품질 측정은 학습에 쓰지 않은 test.jsonl로 별도 수행한다(섹션 6-(4)-(b)).
# 주의: load_best_model_at_end=True는 save_steps가 eval_steps의 배수여야 한다.
EVAL_STEPS = 500
SAVE_STEPS = 500
EVAL_SUBSET_SIZE = 1000       # 0이면 전체 valid 사용
PER_DEVICE_EVAL_BATCH = 8     # seq 1024라 코어(4)보다 크게 잡아도 여유 있음

# 세큐리티 전용 시스템 프롬프트 및 채팅 템플릿 (섹션 7-(1) 비고)
SECURITY_SYSTEM_PROMPT = "당신은 한국어 문자 메시지 보안 분석 도우미입니다."


# ─────────────────────────────────────────────────────────────────────────────
# 데이터 로드 및 세큐리티 채팅 템플릿 변환
# ─────────────────────────────────────────────────────────────────────────────
def build_text(tokenizer, sample):
    """instruction/input/output → 세큐리티 채팅 형식 문자열 (섹션 7-(1) 비고)."""
    user_content = f"{sample['instruction']}\n\n문자 메시지:\n{sample['input']}"

    messages = [
        {"role": "system", "content": SECURITY_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": sample["output"]},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )


def load_dataset(path, tokenizer):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    texts = [build_text(tokenizer, r) for r in rows]
    return Dataset.from_dict({"text": texts})


# ─────────────────────────────────────────────────────────────────────────────
# 모델 로드 (병합 코어를 4bit로 읽어서 그 위에 LoRA 부착)
# ─────────────────────────────────────────────────────────────────────────────
def load_model_tokenizer(merged_dir):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # 병합 모델은 로컬 디렉터리이므로 revision 인자가 필요 없다(CORES05가 저장한
    # 커스텀 코드·토크나이저를 그대로 사용).
    tokenizer = AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        merged_dir,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=MERGED_DIR, type=Path,
                    help="CORES05 병합 모델 위치")
    ap.add_argument("--data", default="/workspace/AIB/dataset/security/processed",
                    type=Path, help="train.jsonl, valid.jsonl 위치")
    args = ap.parse_args()

    if not args.merged.exists():
        raise SystemExit(
            f"병합 모델이 없습니다: {args.merged}\n"
            f"CORES04.py -> CORES05.py를 먼저 실행해 병합 코어 모델을 만드십시오."
        )

    train_path = args.data / "train.jsonl"
    valid_path = args.data / "valid.jsonl"
    for p in (train_path, valid_path):
        if not p.exists():
            raise SystemExit(
                f"파일이 없습니다: {p}\n"
                f"dataset.zip 압축을 먼저 해제하십시오:\n"
                f"  cd {args.data} && unzip -o dataset.zip"
            )

    print("[확인] 학습을 시작하기 전, 로컬에서 아래 감사 결과를 확인했는지 점검하십시오:")
    print("  dataset/security/interim/reports/comprehensive_audit.json (passed: true)")
    print("  2026-07-15 기준 알려진 예외는 README 섹션 5-(1) [알려진 예외] 참조.\n")

    print("병합 모델 로드 중 (4bit, LoRA 부착)...")
    model, tokenizer = load_model_tokenizer(args.merged)

    print("데이터 로드 중...")
    train_ds = load_dataset(train_path, tokenizer)
    valid_ds = load_dataset(valid_path, tokenizer)

    # 학습 중 평가는 부분집합만 사용한다(GPU 시간 절약, 위 설정 주석 참조).
    if EVAL_SUBSET_SIZE and len(valid_ds) > EVAL_SUBSET_SIZE:
        eval_ds = valid_ds.shuffle(seed=SEED).select(range(EVAL_SUBSET_SIZE))
    else:
        eval_ds = valid_ds
    print(f"  train: {len(train_ds)}건 / valid: {len(valid_ds)}건 "
          f"(학습 중 평가에는 {len(eval_ds)}건만 사용, seed={SEED})")
    print("  test.jsonl은 최종 평가 전용이라 학습에 쓰지 않는다.")

    training_args = TrainingArguments(
        output_dir=CKPT_DIR,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        seed=SEED,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        bf16=True,
        logging_steps=10,
        save_steps=SAVE_STEPS,
        eval_steps=EVAL_STEPS,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=3,           # 디스크 절약: 최근 3개만 유지
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",             # wandb 미사용 (원하면 "wandb"로 변경)
        gradient_checkpointing=True,  # VRAM 절약
        optim="paged_adamw_8bit",     # bitsandbytes 8bit optimizer
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        args=training_args,
        packing=False,
    )

    # 체크포인트 재개 (예산 소진·중단 대비)
    resume = None
    if Path(CKPT_DIR).exists():
        ckpts = sorted(Path(CKPT_DIR).glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[1]))
        if ckpts:
            resume = str(ckpts[-1])
            print(f"체크포인트에서 재개: {resume}")

    print("학습 시작")
    trainer.train(resume_from_checkpoint=resume)

    print("어댑터 저장 중...")
    trainer.model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)

    print(f"\n완료: 어댑터 → {ADAPTER_DIR}")
    print("다음 단계: 세큐리티 평가 (섹션 6-(4)-(b)) -- 학습에 쓰지 않은 test.jsonl로 최종 측정")


if __name__ == "__main__":
    main()
