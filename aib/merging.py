"""LoRA 어댑터를 베이스 가중치에 병합해 완성 모델을 만든다 (기본 모델용. 플러그인은 병합하지 않는다).

병합은 양자화하지 않은 bf16 베이스 위에서 한다. 7.8B bf16은 약 16GB다.

EXAONE은 커스텀 모델링 코드(*.py)가 있어야 로드된다. 병합 모델 폴더에 그 파일을
직접 넣고, config.json의 auto_map을 로컬 참조로 바꾼다. auto_map 값에 "--"가 남아
있으면 transformers가 허브의 최신 코드를 받아 와서 커밋 고정이 무력화되고,
transformers 4.43.1에서 ImportError가 난다.
"""

import json
import shutil
from pathlib import Path

import torch
from peft import PeftModel

from aib.config import BASE_MODEL, BASE_REVISION
from aib.modeling import load_model, load_tokenizer


def custom_code_files(base_model) -> list:
    """베이스의 커스텀 모델링 코드 파일 목록. 허브면 고정 커밋 스냅샷에서 가져온다."""
    if str(base_model) == BASE_MODEL:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(repo_id=BASE_MODEL, revision=BASE_REVISION,
                                        allow_patterns=["*.py"]))
    else:
        folder = Path(base_model)
    return sorted(folder.glob("*.py"))


def localize_auto_map(output: Path):
    """auto_map의 "저장소ID--모듈.클래스"를 "모듈.클래스"로 바꾼다."""
    path = output / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    auto_map = cfg.get("auto_map", {})
    local = {k: v.split("--")[-1] for k, v in auto_map.items()}
    if local != auto_map:
        cfg["auto_map"] = local
        path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print("  auto_map을 로컬 참조로 수정")


def merge(base_model, adapter: Path, output: Path):
    if not Path(adapter).is_dir():
        raise SystemExit(f"어댑터가 없습니다: {adapter}")

    print(f"[1/4] 베이스 로드 (bf16): {base_model}")
    model = load_model(base_model, precision="bf16")

    print(f"[2/4] 어댑터 적용 후 병합: {adapter}")
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()

    print(f"[3/4] 저장: {output}")
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output), safe_serialization=True)
    load_tokenizer(base_model).save_pretrained(str(output))

    print("[4/4] 커스텀 모델링 코드 복사")
    files = custom_code_files(base_model)
    if not files:
        raise SystemExit(f"커스텀 코드(*.py)를 찾지 못했습니다: {base_model}")
    for f in files:
        shutil.copy2(f, output / f.name)
    print("  " + ", ".join(f.name for f in files))
    localize_auto_map(output)

    del model
    torch.cuda.empty_cache()
    print(f"\n완료: 병합 모델 → {output}")
