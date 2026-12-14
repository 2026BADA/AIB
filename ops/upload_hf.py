"""
학습 산출물을 Hugging Face Hub에 업로드한다.

Runpod Pod은 켜져 있기만 해도 과금되고, Terminate하면 볼륨까지 사라진다.
산출물을 허브로 빼두어야 Pod 상태와 무관하게 작업을 이어갈 수 있다.

사용법:
    cd /workspace/AIB
    read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && echo
    python ops/upload_hf.py                    # 존재하는 산출물 전부
    python ops/upload_hf.py AIB-Basic-7.8B-LoRA # 특정 저장소만

명명 규범 (aib/config.py)
    AIB-{모델명}-{파라미터수}         완성 모델 (병합 완료, 단독 사용 가능)
    AIB-{모델명}-{파라미터수}-LoRA    어댑터 (베이스 없이는 동작하지 않음)

    로컬 디렉터리 이름을 저장소 이름과 동일하게 맞춰 두었으므로, 어느 폴더가
    어느 저장소인지 대조할 필요가 없다.

주의:
    - 저장소는 private으로 만든다. EXAONE-3.5 라이선스에 비상업 조건이 있어
      공개 전환 전에 원문 확인이 필요하다.
    - 세큐어 어댑터는 베이스가 공개 EXAONE이 아니라 이 프로젝트의 병합 베이직이다.
      adapter_config.json에 로컬 경로가 박혀 있으면 남이 로드할 수 없으므로
      업로드 직전에 허브 ID로 교체한다(아래 fix_base_model 참조).
"""

import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

HF_USER = os.environ.get("HF_USER", "km012489")
BASE_MODEL = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"
BASIC_MODEL = f"{HF_USER}/AIB-Basic-7.8B"

# 순서가 곧 의존 관계다. 완성 모델을 먼저 올려야 어댑터의 base_model 참조가
# 허브에서 실제로 해결된다.
ARTIFACTS = [
    {
        "repo": "AIB-Basic-7.8B",
        "local": "/workspace/AIB-Basic-7.8B",
        "kind": "model",
        "base": BASE_MODEL,
        "desc": "EXAONE-3.5-7.8B-Instruct에 에이브 베이직 LoRA를 병합한 완결 모델. "
                "요약·자료 기반 질의응답·일반 대화를 학습했으며, "
                "에이브 세큐어 등 파생 모델의 공통 베이스다.",
    },
    {
        "repo": "AIB-Basic-7.8B-LoRA",
        "local": "/workspace/AIB-Basic-7.8B-LoRA",
        "kind": "adapter",
        "base": BASE_MODEL,
        "desc": "에이브 베이직 LoRA 어댑터 원본. 이 어댑터를 베이스에 병합한 결과가 "
                f"`{BASIC_MODEL}`이다.",
    },
    {
        "repo": "AIB-Secure-7.8B",
        "local": "/workspace/AIB-Secure-7.8B",
        "kind": "model",
        "base": BASIC_MODEL,
        "desc": "에이브 베이직에 세큐어 LoRA를 병합한 완결 모델(SecureScript05 산출물). "
                "스미싱 문자 3단계 판정(위험·주의·안전)에 특화되어 있으며, "
                "베이직의 요약·질의응답·대화 능력을 이어받는다.",
    },
    {
        "repo": "AIB-Secure-7.8B-LoRA",
        "local": "/workspace/AIB-Secure-7.8B-LoRA",
        "kind": "adapter",
        "base": BASIC_MODEL,
        "desc": "에이브 세큐어 LoRA 어댑터. 스미싱 문자 3단계 판정(위험·주의·안전)에 "
                "특화되어 있다. **베이스가 공개 EXAONE이 아니라 에이브 베이직**이므로 "
                f"`{BASIC_MODEL}` 위에 올려야 동작한다.",
    },
]


def fix_base_model(local: Path, base: str) -> None:
    """adapter_config.json의 base_model_name_or_path를 허브 ID로 교체한다.

    PEFT는 학습 시 로드한 경로를 그대로 기록한다. 세큐어는 로컬 디렉터리
    (/workspace/AIB-Basic-7.8B)에서 로드했으므로 그 경로가 남는데, 그대로
    올리면 다른 환경에서 베이스를 찾지 못한다.
    """
    cfg_path = local / "adapter_config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    old = cfg.get("base_model_name_or_path")
    if old == base:
        return
    cfg["base_model_name_or_path"] = base
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  base_model 교체: {old} -> {base}")


def model_card(art: dict) -> str:
    """허브가 기계적으로 읽는 YAML 머리말 + 사람이 읽는 본문."""
    is_adapter = art["kind"] == "adapter"
    library = "peft" if is_adapter else "transformers"
    tags = ["korean", "exaone"] + (["lora", "peft"] if is_adapter else [])

    if is_adapter:
        usage = f"""```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "{art['base']}"
model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True,
                                             device_map="auto")
model = PeftModel.from_pretrained(model, "{HF_USER}/{art['repo']}")
tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
```"""
    else:
        usage = f"""```python
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "{HF_USER}/{art['repo']}"
model = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True,
                                             device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
```"""

    tag_lines = "\n".join(f"  - {t}" for t in tags)
    return f"""---
library_name: {library}
base_model: {art['base']}
language:
  - ko
tags:
{tag_lines}
license: other
license_name: exaone
license_link: https://huggingface.co/{BASE_MODEL}
---

# {art['repo']}

{art['desc']}

## 사용법

{usage}

EXAONE 채팅 템플릿을 적용해 사용한다(`tokenizer.apply_chat_template`).

## 학습 구성

| 항목 | 값 |
|---|---|
| 베이스 | `{art['base']}` |
| 기법 | QLoRA (4bit NF4 + LoRA), 손실은 응답 토큰에만 |
| LoRA | r=16, alpha=32, dropout=0.05 |
| target_modules | q_proj, k_proj, v_proj, out_proj, c_fc_0, c_fc_1, c_proj |
| seed | 42 |

`target_modules`는 EXAONE의 실제 모듈 이름이며 Llama 계열 관례와 다르다.
Llama 이름을 쓰면 어텐션 일부에만 어댑터가 붙은 채 조용히 학습된다.

## 라이선스

베이스 모델인 [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL})의 라이선스를
따른다. **비상업 조건이 포함되어 있으므로 공개 배포 전에 원문을 확인해야 한다.**

## 학습 데이터 주의

세큐어 계열은 스미싱 문자로 학습되었다. 출력에 원문 URL·전화번호 등
개인정보가 재현되지 않는지 확인한 뒤 사용한다.
"""


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN이 설정되지 않았습니다.\n"
              '  read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && echo',
              file=sys.stderr)
        return 2

    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="*", help="올릴 저장소 이름(생략 시 전부)")
    ap.add_argument("--public", action="store_true",
                    help="공개로 생성(라이선스 확인 전에는 쓰지 말 것)")
    args = ap.parse_args()

    api = HfApi(token=token)
    print("계정:", api.whoami()["name"])

    targets = [a for a in ARTIFACTS if not args.repos or a["repo"] in args.repos]
    if not targets:
        print("해당하는 저장소가 없습니다:", args.repos, file=sys.stderr)
        return 2

    for art in targets:
        local = Path(art["local"])
        if not local.is_dir():
            print(f"건너뜀(없음): {local}")
            continue

        repo_id = f"{HF_USER}/{art['repo']}"
        print(f"\n[{repo_id}] {local}")

        if art["kind"] == "adapter":
            fix_base_model(local, art["base"])

        (local / "README.md").write_text(model_card(art), encoding="utf-8")

        api.create_repo(repo_id, private=not args.public, exist_ok=True)
        api.upload_folder(folder_path=str(local), repo_id=repo_id,
                          commit_message="AIB 학습 산출물")
        print(f"  완료: https://huggingface.co/{repo_id}")

    print("\n모두 끝났습니다. 다음으로 확인하십시오:")
    print("  python ops/upload_hf.py --help  (일부만 다시 올릴 때)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
