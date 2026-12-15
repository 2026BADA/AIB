"""
학습 전 점검

Pod을 새로 띄운 직후, 수 시간짜리 학습을 시작하기 전에 실제 코드를 짧게 지나가 본다.
하나라도 틀리면 멈추고, 끝까지 가면 마지막 줄에 CHECK PASSED가 찍힌다.

    기본 (수 분)           python -u ops/check.py
        1. 손실 구간: 응답 토큰에만 손실이 걸리는지 (aib/training.encode).
           손실 구간을 디코딩하면 정확히 '응답 + 턴 종료 토큰'이어야 한다.
        2. 4bit 로드 (약 5.2GB)
        3. LoRA 부착 (학습 파라미터 41,943,040개)

    리허설 (20~30분)       python -u ops/check.py --full
        기본 점검에 더해, 학습이 끝난 뒤에야 처음 지나가는 경로를 미리 지나간다.
        4. 짧은 학습 (128건, 약 8스텝, 2스텝마다 체크포인트) - 옵티마이저 스텝과 저장
        5. 마지막 체크포인트를 지우고 다시 실행 - 중간 체크포인트에서 재개
        6. bf16 병합 (aib/merging.py)
        7. 병합 모델 평가 (과제마다 2건, eval/EvalScript02.py)
        8. 플러그인을 붙여 평가 (secure 2건)
        산출물은 /workspace/check-* 와 results/_check/ 에 두고 끝나면 지운다.

ops/pipeline.sh는 시작할 때 기본 점검을 자동으로 하고, --rehearsal을 주면 리허설을 한다.
직접 실행할 때:
    cd /workspace/AIB
    python -u ops/check.py --full 2>&1 | tee -a /workspace/logs/ops/check.log
"""

import argparse
import itertools
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aib import config  # noqa: E402  허깅페이스 라이브러리보다 먼저 (캐시 위치)
from aib.prompts import BASIC_SYSTEM, basic_user  # noqa: E402

W = config.WORKSPACE
CKPT, ADAPTER, MERGED = W / "check-ckpt", W / "check-LoRA", W / "check-merged"
RESULTS = REPO / "results" / "_check" / "exp"
N_ROWS = 128


def ensure_data():
    """학습 데이터가 압축된 상태면 푼다 (git으로는 dataset.zip만 받는다)."""
    import zipfile
    for model in ("basic", "secure"):
        folder = config.data_dir(model)
        if not (folder / "train.jsonl").exists():
            zipfile.ZipFile(folder / "dataset.zip").extractall(folder)
            print(f"압축 해제: {folder}")


# ── 단계 (각 단계는 GPU 메모리를 깨끗이 쓰도록 별도 프로세스로 실행한다) ───────────────────
def stage_basic():
    from aib.modeling import load_model, load_tokenizer
    from aib.training import IGNORE, attach_lora, encode

    tokenizer = load_tokenizer(config.BASE_MODEL)
    answer = "에이브는 자료를 요약하고 질문에 답하는 한국어 AI 어시스턴트입니다."
    item = encode(tokenizer, BASIC_SYSTEM, "자기소개 해 줘.", answer, 2048)
    loss_ids = [t for t in item["labels"] if t != IGNORE]
    decoded = tokenizer.decode(loss_ids)
    print(f"[1] 프롬프트 {len(item['labels']) - len(loss_ids)}토큰(손실 제외) / "
          f"응답 {len(loss_ids)}토큰(손실 대상): {decoded!r}")
    if not decoded.startswith(answer) or tokenizer.eos_token not in decoded:
        raise SystemExit("손실 구간이 '응답 + 턴 종료 토큰'이 아닙니다. 채팅 템플릿을 확인하십시오.")

    model = load_model(config.BASE_MODEL, precision="4bit")
    print(f"[2] 4bit 로드: {model.get_memory_footprint() / 1e9:.2f} GB")
    model = attach_lora(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[3] LoRA 학습 파라미터: {trainable:,}")
    if trainable != config.EXPECTED_TRAINABLE_PARAMS:
        raise SystemExit("LoRA가 일부 모듈에만 붙었습니다. config.LORA_TARGET_MODULES를 확인하십시오.")


def stage_train():
    """BasicScript02와 같은 설정으로, 데이터만 앞 128건으로 줄여 학습한다."""
    from aib.training import TrainSettings, run
    counter = itertools.count()
    data = config.data_dir("basic")
    run(TrainSettings(
        base_model=config.BASE_MODEL,
        system_prompt=BASIC_SYSTEM,
        build_user=basic_user,
        train_file=data / "train.jsonl",
        valid_file=data / "valid.jsonl",
        ckpt_dir=CKPT,
        adapter_dir=ADAPTER,
        epochs=1,
        select=lambda row: next(counter) < N_ROWS,
        learning_rate=2e-4,
        batch_size=2,
        grad_accum=8,
        eval_batch_size=4,
        max_seq_length=2048,
        eval_steps=2,
        eval_subset=16,
    ))


def stage_merge():
    from aib.merging import merge
    merge(config.BASE_MODEL, ADAPTER, MERGED)


STAGES = {"basic": stage_basic, "train": stage_train, "merge": stage_merge}


# ── 실행 ──────────────────────────────────────────────────────────────────────
def run_step(title, cmd, must_contain=None):
    """명령을 실행하며 출력을 그대로 흘려 보내고, 실패하면 멈춘다."""
    print(f"\n===== {title} =====", flush=True)
    proc = subprocess.Popen(cmd, cwd=REPO, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    output = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        output.append(line)
    if proc.wait() != 0:
        raise SystemExit(f"실패: {title}")
    if must_contain and must_contain not in "".join(output):
        raise SystemExit(f"실패: {title} ('{must_contain}'가 출력에 없음)")


def self_stage(name):
    return [sys.executable, "-u", __file__, "--stage", name]


def cleanup():
    for path in (CKPT, ADAPTER, MERGED, RESULTS.parent):
        shutil.rmtree(path, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="리허설까지 (20~30분)")
    ap.add_argument("--stage", choices=list(STAGES), help=argparse.SUPPRESS)  # 내부용
    args = ap.parse_args()

    if args.stage:
        STAGES[args.stage]()
        return

    ensure_data()
    run_step("[1~3] 손실 구간, 4bit 로드, LoRA 부착", self_stage("basic"))
    if args.full:
        cleanup()
        evaluate = [sys.executable, "-u", "eval/EvalScript02.py", "--out", str(RESULTS),
                    "--model", str(MERGED), "--limit", "2"]
        run_step("[4] 짧은 학습 (2스텝마다 체크포인트)", self_stage("train"))
        last = max(CKPT.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        print(f"지움: {last}")
        shutil.rmtree(last)
        shutil.rmtree(ADAPTER)
        run_step("[5] 중간 체크포인트에서 재개", self_stage("train"), must_contain="재개:")
        run_step("[6] bf16 병합", self_stage("merge"))
        run_step("[7] 병합 모델 평가 (과제마다 2건)", evaluate + ["--alias", "check"])
        run_step("[8] 플러그인을 붙여 평가 (secure 2건)",
                 evaluate + ["--alias", "check-plugin", "--plugin", str(ADAPTER), "--tasks", "secure"])
        cleanup()
    print("\nCHECK PASSED" + (" (리허설 포함)" if args.full else ""))


if __name__ == "__main__":
    main()
