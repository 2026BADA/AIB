"""
학습 전 환경 스모크 테스트 (README 섹션 4-(0), 섹션 6-(1))

Pod을 새로 띄운 직후, 본 학습(CORES04/SECUS04)에 GPU 시간을 쓰기 전에
4bit 로드와 LoRA 부착이 정상인지 짧게 확인한다. 여기서 실패하면 수 시간짜리
학습을 시작한 뒤에야 문제를 발견하는 사태를 막을 수 있다.

사용법:
    cd /workspace/AIB
    python -u ops/smoke.py 2>&1 | tee -a /workspace/logs/ops/smoke.log

통과 기준 두 가지를 반드시 눈으로 확인한다.
    4bit 로드 OK: 5.17 GB
    trainable params: 41,943,040 || ... || 0.5336
"""

import os

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
# 캐시를 볼륨에 두어 Pod을 중지·재시작해도 15.6GB를 다시 받지 않는다
# (컨테이너 디스크는 중지 시 초기화된다 -- 섹션 3-(4) 참조).
os.environ["HF_HOME"] = "/workspace/.cache/huggingface"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_NAME = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
COMMIT = "0ff6b5ec7c13b049b253a16a889aa269e6b79a94"

# CORES04/SECUS04와 반드시 같은 값을 써야 스모크 테스트가 의미를 갖는다.
# EXAONE의 실제 모듈 이름이며 Llama 계열 관례(o_proj/gate_proj/up_proj/
# down_proj)와 다르다. 그 이름을 쓰면 어텐션 q/k/v 3개만 매칭되고 out_proj와
# MLP 3종에는 어댑터가 조용히 누락된다 -- 오류가 나지 않아 알아채기 어렵다.
# 정상이면 41,943,040(0.5336%), 이름이 틀리면 9,437,184(0.121%)로 떨어진다.
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj",
                  "c_fc_0", "c_fc_1", "c_proj"]

EXPECTED_TRAINABLE = 41_943_040


def main():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, revision=COMMIT)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        revision=COMMIT,
    )
    print("4bit 로드 OK:", round(model.get_memory_footprint() / 1e9, 2), "GB")

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGET_MODULES,
    ))
    model.print_trainable_parameters()

    # 눈으로 확인하는 절차에만 기대지 않고 스크립트가 직접 판정한다.
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != EXPECTED_TRAINABLE:
        raise SystemExit(
            f"학습 파라미터가 {trainable:,}로 기대값 {EXPECTED_TRAINABLE:,}과 다릅니다.\n"
            f"target_modules 이름이 EXAONE과 맞지 않을 수 있습니다(섹션 6-(1) 참조).\n"
            f"이 상태로 학습하면 어댑터가 일부 모듈에만 붙은 채 수 시간이 낭비됩니다."
        )

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
