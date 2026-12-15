"""
학습 산출물을 Hugging Face Hub의 BADA AI 조직(ID: 2026BADA)에 업로드한다.

Runpod Pod은 켜져 있기만 해도 과금되고, Terminate하면 볼륨까지 사라진다.
산출물을 허브로 빼두어야 Pod 상태와 무관하게 작업을 이어갈 수 있다.

사용법:
    cd /workspace/AIB
    read -rsp "HF token: " HF_TOKEN && export HF_TOKEN && echo
    python ops/upload_hf.py                        # 존재하는 산출물 전부
    python ops/upload_hf.py AIB-1.1-Secure-LoRA    # 특정 저장소만

올리는 것 (이름은 aib/config.py가 정한다, README '명칭 규범' 참조)
    AIB-1.1-7.8B           기본 모델. 병합 완성 모델이며 단독으로 쓴다
    AIB-1.1-7.8B-LoRA      기본 모델의 학습 원본 어댑터 (EXAONE 위)
    AIB-1.1-{플러그인}-LoRA  플러그인. 기본 모델 위에 얹어 쓴다

주의:
    - 저장소는 private으로 만든다. EXAONE-3.5 라이선스에 비상업 조건이 있어
      공개 전환 전에 원문 확인이 필요하다.
    - 플러그인의 adapter_config.json에는 학습 때 읽은 기본 모델의 로컬 경로가 남는다.
      그대로 올리면 다른 환경에서 기본 모델을 찾지 못하므로 허브 ID로 교체한다(fix_base_model).
"""

import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aib import config  # noqa: E402

BASE_MODEL = config.BASE_MODEL
BASIC_MODEL = config.hub_id(config.BASIC_NAME)
VERSION = config.AIB_VERSION


def artifacts() -> list:
    """올릴 산출물 목록. 순서가 곧 의존 관계다(기본 모델을 먼저 올려야 플러그인의 참조가 풀린다)."""
    items = [
        {
            "repo": config.BASIC_NAME,
            "local": config.merged_dir(config.BASIC_NAME),
            "kind": "model",
            "base": BASE_MODEL,
            "desc": f"에이브 AIB {VERSION} 기본 모델. EXAONE-3.5-7.8B-Instruct에 요약·자료 기반 "
                    "질의응답·일반 대화를 학습한 LoRA를 병합한 완성 모델이다. "
                    "플러그인은 모두 이 모델 위에 얹어 쓴다.",
        },
        {
            "repo": f"{config.BASIC_NAME}-LoRA",
            "local": config.adapter_dir(config.BASIC_NAME),
            "kind": "adapter",
            "base": BASE_MODEL,
            "desc": f"AIB {VERSION} 기본 모델의 학습 원본 어댑터. EXAONE에 병합한 결과가 `{BASIC_MODEL}`이다.",
        },
    ]
    for plugin, title in config.PLUGINS.items():
        name = config.plugin_name(plugin)
        items.append({
            "repo": f"{name}-LoRA",
            "local": config.adapter_dir(name),
            "kind": "plugin",
            "base": BASIC_MODEL,
            "desc": f"AIB {VERSION}용 {title} 플러그인(LoRA 어댑터). **베이스가 공개 EXAONE이 아니라 "
                    f"`{BASIC_MODEL}`**이므로 그 위에 붙여야 동작한다. 다른 버전의 기본 모델에는 쓸 수 없다.",
        })
    return items


def fix_base_model(local: Path, base: str) -> None:
    """adapter_config.json의 base_model_name_or_path를 허브 ID로 교체한다.

    PEFT는 학습 시 로드한 경로를 그대로 기록한다. 플러그인은 로컬 기본 모델
    (/workspace/AIB-1.1-7.8B)에서 학습하므로 그 경로가 남는데, 그대로
    올리면 다른 환경에서 기본 모델을 찾지 못한다.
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
    is_adapter = art["kind"] in ("adapter", "plugin")
    library = "peft" if is_adapter else "transformers"
    tags = ["korean", "exaone"] + (["lora", "peft"] if is_adapter else [])

    if is_adapter:
        usage = f"""```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "{art['base']}"
model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True,
                                             device_map="auto")
model = PeftModel.from_pretrained(model, "{config.hub_id(art['repo'])}")
tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
```"""
    else:
        usage = f"""```python
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "{config.hub_id(art['repo'])}"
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

    targets = [a for a in artifacts() if not args.repos or a["repo"] in args.repos]
    if not targets:
        print("해당하는 저장소가 없습니다:", args.repos, file=sys.stderr)
        return 2

    for art in targets:
        local = Path(art["local"])
        if not local.is_dir():
            print(f"건너뜀(없음): {local}")
            continue

        repo_id = config.hub_id(art['repo'])
        print(f"\n[{repo_id}] {local}")

        if art["kind"] in ("adapter", "plugin"):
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
