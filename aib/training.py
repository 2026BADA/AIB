"""QLoRA 학습 (기본 모델·플러그인 공통).

핵심: 손실은 어시스턴트 응답 토큰에만 건다(completion-only).
    예전 학습(SFTTrainer 기본값)은 시스템·지시문·자료까지 전부 손실에 넣었다.
    그때 학습 문자 중 응답은 12.3%뿐이어서, 학습 대부분이 지시 따르기가 아니라
    신문기사·위키 지문을 다시 외우는 데 쓰였다.

토큰화 방식:
    프롬프트(= 생성 직전까지)와 응답을 따로 토큰화해 이어 붙인다.
    추론할 때도 프롬프트만 토큰화한 뒤 이어서 생성하므로, 학습과 추론의 토큰 경계가 같다.
    labels는 프롬프트 구간을 -100(무시)으로 채운다.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

# ── 체크포인트 재개용 torch.load 호환 처리 ───────────────────────────────────
# PyTorch 2.6부터 torch.load의 weights_only 기본값이 True가 되었는데, 고정 버전인
# transformers 4.43.1은 재개 경로에서 이 인자를 넘기지 않아 rng_state.pth를 읽다가
# UnpicklingError로 죽는다. 이 스크립트가 직접 만든 체크포인트만 읽으므로 예전
# 기본값(False)으로 되돌린다. 호출부가 값을 명시하면 그 값을 따른다.
_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat

from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments  # noqa: E402

from aib import config  # noqa: E402
from aib.modeling import load_model, load_tokenizer  # noqa: E402
from aib.prompts import build_messages  # noqa: E402

IGNORE = -100


@dataclass
class TrainSettings:
    """학습 한 번에 필요한 값. 기본 모델·플러그인 학습 스크립트가 각자 채워서 넘긴다."""
    base_model: str            # 허브 ID 또는 로컬 병합 모델 폴더
    system_prompt: str
    build_user: Callable       # 데이터 한 건 → 사용자 발화 문자열
    train_file: Path
    valid_file: Path
    ckpt_dir: Path
    adapter_dir: Path
    epochs: float
    learning_rate: float
    batch_size: int
    grad_accum: int
    eval_batch_size: int
    max_seq_length: int
    warmup_ratio: float = 0.05
    eval_steps: int = 500      # eval_loss 기록과 체크포인트 저장 간격
    eval_subset: int = 1000    # 학습 중 eval_loss는 이 수만큼만 계산 (0이면 전체)
    seed: int = config.SEED
    # 학습 데이터 중 쓸 행을 고르는 함수 (데이터 규모 실험). None이면 전부 쓴다.
    select: Callable = None
    # True면 eval_loss가 가장 낮았던 체크포인트를 최종 어댑터로 쓴다. False면 마지막 스텝.
    # 기본 모델은 False다. 데이터 규모 실험에서 모든 모델이 자기 데이터를 끝까지 보아야
    # 비교가 성립하고, eval 간격(500스텝)과 마지막 스텝이 어긋나면 마지막 데이터가
    # 버려질 수 있기 때문이다.
    load_best: bool = False


# ── 데이터 ──────────────────────────────────────────────────────────────────
def encode(tokenizer, system, user, answer, max_len):
    """한 건을 input_ids/labels로 바꾼다. max_len을 넘으면 None(학습에서 제외)."""
    prompt_text = tokenizer.apply_chat_template(
        build_messages(system, user), tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(
        build_messages(system, user, answer), tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("채팅 템플릿의 프롬프트 부분이 전체 문자열의 앞부분과 다릅니다.")
    completion_text = full_text[len(prompt_text):]   # 응답 + 턴 종료 토큰

    prompt_ids = tokenizer(prompt_text)["input_ids"]
    completion_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + completion_ids
    if len(input_ids) > max_len:
        return None
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE] * len(prompt_ids) + completion_ids,
    }


def load_encoded(path, tokenizer, s: TrainSettings, select=None):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if select:
        rows = [r for r in rows if select(r)]
    encoded, dropped = [], 0
    for r in rows:
        item = encode(tokenizer, s.system_prompt, s.build_user(r), r["output"],
                      s.max_seq_length)
        if item is None:
            dropped += 1
        else:
            encoded.append(item)

    n_tokens = sum(len(e["input_ids"]) for e in encoded)
    n_loss = sum(sum(1 for t in e["labels"] if t != IGNORE) for e in encoded)
    print(f"  {Path(path).name}: {len(encoded)}건 사용, {dropped}건 제외(길이 {s.max_seq_length} 초과)")
    print(f"    전체 토큰 {n_tokens:,} / 손실 대상(응답) 토큰 {n_loss:,} "
          f"({n_loss / max(n_tokens, 1):.1%})")
    return Dataset.from_list(encoded)


# ── 모델 ────────────────────────────────────────────────────────────────────
def attach_lora(model):
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    ))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  학습 파라미터: {trainable:,}")
    if trainable != config.EXPECTED_TRAINABLE_PARAMS:
        print(f"  [경고] 예상값 {config.EXPECTED_TRAINABLE_PARAMS:,}과 다릅니다. "
              "LORA_TARGET_MODULES를 확인하십시오.")
    return model


def latest_checkpoint(ckpt_dir: Path):
    ckpts = sorted(Path(ckpt_dir).glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


# ── 실행 ────────────────────────────────────────────────────────────────────
def run(s: TrainSettings):
    random.seed(s.seed)
    for p in (s.train_file, s.valid_file):
        if not Path(p).exists():
            raise SystemExit(f"파일이 없습니다: {p}\n"
                             f"dataset.zip을 먼저 푸십시오: cd {Path(p).parent} && unzip -o dataset.zip")

    print(f"[1/3] 모델 로드 (4bit): {s.base_model}")
    tokenizer = load_tokenizer(s.base_model, padding_side="right")
    model = attach_lora(load_model(s.base_model, precision="4bit"))

    print("[2/3] 데이터 토큰화")
    train_ds = load_encoded(s.train_file, tokenizer, s, s.select)
    valid_ds = load_encoded(s.valid_file, tokenizer, s)
    if s.eval_subset and len(valid_ds) > s.eval_subset:
        valid_ds = valid_ds.shuffle(seed=s.seed).select(range(s.eval_subset))
    print(f"  학습 중 eval_loss 계산: {len(valid_ds)}건 (seed={s.seed})")

    args = TrainingArguments(
        output_dir=str(s.ckpt_dir),
        num_train_epochs=s.epochs,
        learning_rate=s.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=s.warmup_ratio,
        per_device_train_batch_size=s.batch_size,
        gradient_accumulation_steps=s.grad_accum,
        per_device_eval_batch_size=s.eval_batch_size,
        eval_strategy="steps",
        eval_steps=s.eval_steps,
        save_strategy="steps",
        save_steps=s.eval_steps,
        save_total_limit=3,
        load_best_model_at_end=s.load_best,
        metric_for_best_model="eval_loss",
        logging_steps=10,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        remove_unused_columns=False,
        report_to="none",
        seed=s.seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True,
                                             label_pad_token_id=IGNORE),
    )

    resume = latest_checkpoint(s.ckpt_dir)
    print(f"[3/3] 학습 시작" + (f" (재개: {resume})" if resume else ""))
    trainer.train(resume_from_checkpoint=resume)
    final = trainer.evaluate()                   # 마지막 스텝의 eval_loss도 기록한다
    print(f"  최종 eval_loss: {final['eval_loss']:.4f} (step {trainer.state.global_step})")

    trainer.model.save_pretrained(str(s.adapter_dir))
    tokenizer.save_pretrained(str(s.adapter_dir))
    print(f"\n완료: 어댑터 → {s.adapter_dir}")
