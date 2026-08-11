"""
에이브 코어 QLoRA 파인튜닝 스크립트
관련 문서: AIB 개발 마크다운 섹션 6-(0)~(2), 섹션 9 Step 3

실행 위치: Runpod A40 (GPU 필요)
입력: dataset/core/processed/train.jsonl, valid.jsonl
      (dataset.zip 압축 해제 결과)
출력: /workspace/AIB-Core-7.8B-ckpt/ (체크포인트, 볼륨에 영구 저장)
      /workspace/AIB-Core-7.8B-LoRA/ (최종 LoRA 어댑터)

핵심 설계:
    - 4bit NF4 양자화 + LoRA (QLoRA)
    - 체크포인트를 볼륨(/workspace)에 저장하여 Pod 재시작 후에도 유지
    - 중단 시 마지막 체크포인트에서 자동 재개 (예산 소진 대비)

사용법:
    # 1. 데이터 압축 해제
    cd /workspace/AIB/dataset/core/processed
    unzip -o dataset.zip

    # 2. 학습 실행 (백그라운드 권장)
    cd /workspace/AIB
    export HF_HUB_ENABLE_HF_TRANSFER=0
    mkdir -p /workspace/logs
    nohup python -u dataset/core/scripts/CORES04.py >> /workspace/logs/core.log 2>&1 &
    tail -f /workspace/logs/core.log

    # -u 는 생략하면 안 된다. 파일로 리다이렉트하면 stdout이 8KB 블록 버퍼링으로
    #   바뀌어, logging_steps=10 · 18초/스텝 기준 loss 로그가 약 3.8시간치씩 묶였다가
    #   한꺼번에 쏟아진다. 진행 상황을 볼 수 없을 뿐 아니라, 프로세스가 SIGKILL로
    #   죽으면 버퍼에 남아 있던 로그가 통째로 유실되어 사인 규명이 불가능해진다.
    #   (tqdm 진행바는 stderr로 나가 즉시 flush되므로 이 영향을 받지 않는다.)
    # >> 로 이어붙여 이전 실행 기록을 보존한다. > 를 쓰면 재개할 때마다 지워진다.
    # 중단 후 재개: 같은 명령을 다시 실행하면 마지막 체크포인트에서 이어짐
"""

import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import argparse
import json
from pathlib import Path

import torch

# 체크포인트 재개를 위한 torch.load 호환 처리 (섹션 2-(1) 참조).
# PyTorch 2.6에서 torch.load의 weights_only 기본값이 False에서 True로 바뀌었으나,
# 커밋 고정된 transformers 4.43.1은 그 이전 버전이라 재개 경로(_load_rng_state,
# _load_optimizer_and_scheduler)에서 이 인자를 넘기지 않는다. 그 결과
# rng_state.pth 안의 numpy 난수 상태를 읽다가 UnpicklingError로 죽어 재개가
# 아예 불가능하다(오류는 학습 시작 시점이 아니라 재개 시점에만 드러난다).
# 여기서 읽는 대상은 이 스크립트가 직접 만든 체크포인트뿐이므로 예전 기본값으로
# 되돌린다. 호출부가 weights_only를 명시한 경우에는 그 값을 그대로 존중한다.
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
# 설정 (마크다운 섹션 6)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_NAME = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
COMMIT = "0ff6b5ec7c13b049b253a16a889aa269e6b79a94"

# 볼륨(영구 저장소)에 저장 — Pod 재시작 후에도 유지
CKPT_DIR = "/workspace/AIB-Core-7.8B-ckpt"
ADAPTER_DIR = "/workspace/AIB-Core-7.8B-LoRA"

# LoRA 설정 (섹션 6-(1))
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
# EXAONE의 실제 모듈 이름을 쓴다. Llama 계열 관례(o_proj/gate_proj/up_proj/
# down_proj)와 달라서, 그 이름을 쓰면 어텐션 q/k/v 3개만 매칭되고 out_proj와
# MLP 3종에는 어댑터가 붙지 않는다(에러 없이 조용히 누락되므로 주의).
# 정상 부착 시 학습 파라미터는 41.9M이며, 잘못된 이름이면 9.4M로 떨어진다.
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj",
                  "c_fc_0", "c_fc_1", "c_proj"]

# 학습 하이퍼파라미터 (섹션 6-(2))
PER_DEVICE_BATCH = 2
GRAD_ACCUM = 8               # 실질 배치 16
# 당초 2 epoch였으나 A40 실측 약 17s/step에서 총 35시간($16)이 되어 예산을 넘긴다.
# 1 epoch(3,760스텝, 약 18시간)로 낮춰 세큐리티 학습까지 예산 안에서 마친다.
# (섹션 6-(2) [학습 시간 실측과 epoch 조정] 참조)
NUM_EPOCHS = 1
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 2048
WARMUP_RATIO = 0.05
SEED = 42                    # 재현성 기록용 (섹션 6-(4))

# 학습 중 평가 설정 (섹션 6-(2) [학습 중 평가 비용] 참조)
#   eval은 loss 수렴 확인용이며 모델 품질 측정이 아니다. 전체 valid(6,685건)를
#   100스텝마다 돌리면 평가 횟수 75회 × 6,685건 = 50만 건으로 학습 시간과
#   맞먹는 GPU 시간을 평가에만 쓰게 된다. 따라서 주기를 500스텝으로 늘리고
#   평가는 고정 시드로 뽑은 부분집합만 사용한다(15회 × 1,000건 = 1.5만 건).
#   최종 품질 측정은 학습과 분리해 전체 세트로 수행한다(섹션 6-(4)).
# 주의: load_best_model_at_end=True는 save_steps가 eval_steps의 배수일 것을
#   요구하므로 두 값을 함께 바꿔야 한다.
EVAL_STEPS = 500
SAVE_STEPS = 500
EVAL_SUBSET_SIZE = 1000      # 0이면 전체 valid 사용
PER_DEVICE_EVAL_BATCH = 4    # seq 2048 기준 보수적 설정 (기본값 8은 OOM 여지)


# ─────────────────────────────────────────────────────────────────────────────
# 데이터 로드 및 EXAONE 채팅 템플릿 변환
# ─────────────────────────────────────────────────────────────────────────────
def build_text(tokenizer, sample):
    """task/instruction/input/output → EXAONE 채팅 형식 문자열."""
    user_content = sample["instruction"]
    if sample.get("input", "").strip():
        user_content += "\n\n" + sample["input"]

    messages = [
        {"role": "system",
         "content": "You are EXAONE model from LG AI Research, a helpful assistant."},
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
# 모델 로드 (4bit 양자화)
# ─────────────────────────────────────────────────────────────────────────────
def load_model_tokenizer():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, trust_remote_code=True, revision=COMMIT
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        revision=COMMIT,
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
    ap.add_argument("--data", default="/workspace/AIB/dataset/core/processed",
                    type=Path, help="train.jsonl, valid.jsonl 위치")
    args = ap.parse_args()

    train_path = args.data / "train.jsonl"
    valid_path = args.data / "valid.jsonl"
    for p in (train_path, valid_path):
        if not p.exists():
            raise SystemExit(
                f"파일이 없습니다: {p}\n"
                f"dataset.zip 압축을 먼저 해제하십시오:\n"
                f"  cd {args.data} && unzip -o dataset.zip"
            )

    print("모델 로드 중...")
    model, tokenizer = load_model_tokenizer()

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
    print("다음 단계: CORES05.py 로 어댑터를 베이스에 병합")


if __name__ == "__main__":
    main()