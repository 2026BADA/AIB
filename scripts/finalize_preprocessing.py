from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "prepared_dataset"
REPORTS = PREPARED / "reports"

REQUIRED_COLUMNS = [
    "id",
    "source_file",
    "source_row",
    "source_label",
    "source_supervision",
    "label",
    "phishing_type",
    "non_phishing_type",
    "risk_level",
    "masked_text",
    "normalized_text",
    "evidence_tags",
    "has_url",
    "url_count",
    "has_phone",
    "phone_count",
    "known_bad_url_match",
    "group_hash",
    "needs_review",
    "duplicate_count",
    "split",
]

SFT_REQUIRED_KEYS = {
    "instruction",
    "input",
    "output",
    "label",
    "phishing_type",
    "non_phishing_type",
    "has_url",
    "url_count",
    "has_phone",
    "phone_count",
    "known_bad_url_match",
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"01[016789]-?\d{3,4}-?\d{4}")
URL_PREFIX_RE = re.compile(r"(?i)(?:https?://|hxxps?://|www\.)")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def count_jsonl(path: Path) -> tuple[int, int]:
    count = 0
    errors = 0
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            count += 1
            try:
                item = json.loads(line)
                if not SFT_REQUIRED_KEYS.issubset(item):
                    errors += 1
            except json.JSONDecodeError:
                errors += 1
    return count, errors


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def validate() -> dict[str, Any]:
    clean_all = read_csv(PREPARED / "clean_messages_all.csv")
    dedup = read_csv(PREPARED / "clean_messages_dedup.csv")
    review = read_csv(PREPARED / "review_required.csv")
    known_bad = read_csv(PREPARED / "known_bad_urls.csv")
    sensitive_counts_path = REPORTS / "sensitive_content_filter_counts.csv"
    sensitive_removed_rows = 0
    if sensitive_counts_path.exists():
        sensitive_counts = read_csv(sensitive_counts_path)
        matched = sensitive_counts.loc[
            sensitive_counts["sensitive_content_tag"] == "any_sensitive_content", "count"
        ]
        if not matched.empty:
            sensitive_removed_rows = int(matched.iloc[0])
    duplicate_counts_path = REPORTS / "duplicate_filter_counts.csv"
    duplicate_removed_rows = 0
    if duplicate_counts_path.exists():
        duplicate_counts = read_csv(duplicate_counts_path)
        matched = duplicate_counts.loc[
            duplicate_counts["metric"] == "duplicate_removed_rows", "count"
        ]
        if not matched.empty:
            duplicate_removed_rows = int(matched.iloc[0])

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dedup.columns]
    split_counts = dedup["split"].value_counts().to_dict()
    label_counts = dedup["label"].value_counts().to_dict()
    phishing_counts = (
        dedup.loc[dedup["label"] == "phishing", "phishing_type"].value_counts().to_dict()
    )
    non_phishing_counts = (
        dedup.loc[dedup["label"] != "phishing", "non_phishing_type"].value_counts().to_dict()
    )

    split_group_leaks = 0
    for _, group in dedup.groupby("group_hash"):
        if group["split"].nunique() > 1:
            split_group_leaks += 1

    split_csv_counts: dict[str, int] = {}
    jsonl_counts: dict[str, int] = {}
    jsonl_errors: dict[str, int] = {}
    for split in ["train", "validation", "test"]:
        split_frame = read_csv(PREPARED / "splits" / f"{split}.csv")
        split_csv_counts[split] = len(split_frame)
        count, errors = count_jsonl(PREPARED / "sft" / f"{split}.jsonl")
        jsonl_counts[split] = count
        jsonl_errors[split] = errors

    category_counts: dict[str, int] = {}
    for path in sorted((PREPARED / "by_category").glob("*.csv")):
        category_counts[path.stem] = len(read_csv(path))

    masked_text = dedup["masked_text"].fillna("")
    url_count = pd.to_numeric(dedup["url_count"], errors="coerce")
    phone_count = pd.to_numeric(dedup["phone_count"], errors="coerce")
    url_placeholder_count = masked_text.str.count(r"<(?:KNOWN_BAD_)?URL>")
    phone_placeholder_count = masked_text.str.count(r"<PHONE>")
    url_feature_mismatch = (
        url_count.isna()
        | (bool_series(dedup["has_url"]) != url_count.gt(0))
        | url_placeholder_count.ne(url_count)
    )
    phone_feature_mismatch = (
        phone_count.isna()
        | (bool_series(dedup["has_phone"]) != phone_count.gt(0))
        | phone_placeholder_count.ne(phone_count)
    )
    checks = {
        "required_columns_present": not missing_columns,
        "missing_columns": missing_columns,
        "all_rows": len(clean_all),
        "deduplicated_rows": len(dedup),
        "normal_message_sensitive_content_removed_rows": sensitive_removed_rows,
        "duplicate_removed_rows": duplicate_removed_rows,
        "review_required_rows": len(review),
        "known_bad_url_rows": len(known_bad),
        "label_counts": label_counts,
        "phishing_type_counts": phishing_counts,
        "non_phishing_type_counts": non_phishing_counts,
        "split_counts": split_counts,
        "split_csv_counts": split_csv_counts,
        "jsonl_counts": jsonl_counts,
        "jsonl_errors": jsonl_errors,
        "duplicate_group_hash_rows": int(dedup["group_hash"].duplicated().sum()),
        "split_group_leaks": split_group_leaks,
        "email_like_remaining": int(masked_text.str.contains(EMAIL_RE).sum()),
        "phone_like_remaining": int(masked_text.str.contains(PHONE_RE).sum()),
        "url_prefix_remaining": int(masked_text.str.contains(URL_PREFIX_RE).sum()),
        "url_feature_mismatch_rows": int(url_feature_mismatch.sum()),
        "phone_feature_mismatch_rows": int(phone_feature_mismatch.sum()),
        "rows_with_url": int(bool_series(dedup["has_url"]).sum()),
        "rows_with_phone": int(bool_series(dedup["has_phone"]).sum()),
        "category_file_count": len(category_counts),
        "category_rows_total": sum(category_counts.values()),
        "needs_review_rows_from_flag": int(bool_series(dedup["needs_review"]).sum()),
    }

    checks["passed"] = all(
        [
            checks["required_columns_present"],
            checks["duplicate_group_hash_rows"] == 0,
            checks["split_group_leaks"] == 0,
            checks["email_like_remaining"] == 0,
            checks["phone_like_remaining"] == 0,
            checks["url_prefix_remaining"] == 0,
            checks["url_feature_mismatch_rows"] == 0,
            checks["phone_feature_mismatch_rows"] == 0,
            sum(split_csv_counts.values()) == len(dedup),
            split_csv_counts == jsonl_counts,
            all(value == 0 for value in jsonl_errors.values()),
            checks["category_rows_total"] == len(dedup),
            checks["review_required_rows"] == checks["needs_review_rows_from_flag"],
        ]
    )
    checks["category_counts"] = category_counts
    return checks


def file_manifest() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(PREPARED.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "manifest.json":
            continue
        rel = path.relative_to(PREPARED).as_posix()
        rows.append(
            {
                "path": rel,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_validation_markdown(checks: dict[str, Any]) -> None:
    lines = [
        "# Preprocessing Validation",
        "",
        f"- passed: `{checks['passed']}`",
        f"- all_rows: {checks['all_rows']}",
        f"- deduplicated_rows: {checks['deduplicated_rows']}",
        f"- normal_message_sensitive_content_removed_rows: {checks['normal_message_sensitive_content_removed_rows']}",
        f"- duplicate_removed_rows: {checks['duplicate_removed_rows']}",
        f"- review_required_rows: {checks['review_required_rows']}",
        f"- known_bad_url_rows: {checks['known_bad_url_rows']}",
        f"- duplicate_group_hash_rows: {checks['duplicate_group_hash_rows']}",
        f"- split_group_leaks: {checks['split_group_leaks']}",
        f"- email_like_remaining: {checks['email_like_remaining']}",
        f"- phone_like_remaining: {checks['phone_like_remaining']}",
        f"- url_prefix_remaining: {checks['url_prefix_remaining']}",
        f"- url_feature_mismatch_rows: {checks['url_feature_mismatch_rows']}",
        f"- phone_feature_mismatch_rows: {checks['phone_feature_mismatch_rows']}",
        f"- rows_with_url: {checks['rows_with_url']}",
        f"- rows_with_phone: {checks['rows_with_phone']}",
        "",
        "## Label Counts",
    ]
    for label, count in checks["label_counts"].items():
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Split Counts"])
    for split, count in checks["split_counts"].items():
        lines.append(f"- {split}: {count}")
    lines.extend(["", "## JSONL Errors"])
    for split, count in checks["jsonl_errors"].items():
        lines.append(f"- {split}: {count}")
    (REPORTS / "preprocessing_validation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_dataset_card(checks: dict[str, Any]) -> None:
    lines = [
        "# AIB Security Prepared Dataset",
        "",
        "이 데이터셋은 `datasets/`의 원본 문자/URL 데이터를 전처리해 만든 "
        "스미싱 탐지 파인튜닝용 정리본입니다. 원문 직접 노출을 줄이기 위해 "
        "`masked_text` 중심으로 사용합니다.",
        "",
        "## Intended Use",
        "",
        "- EXAONE 기반 스미싱 탐지 LoRA/QLoRA 파인튜닝",
        "- 피싱 유형별 샘플 검토",
        "- URL 룩업 결과와 텍스트 위험 신호를 결합한 보조 판정 실험",
        "",
        "## Source Files",
        "",
        "- `datasets/KOR_phishing_data_raw.csv`",
        "- `datasets/lgaidataset.csv`",
        "- `datasets/SMSSmishCollection.txt`",
        "- `datasets/*URL*.csv` URL 보조 사전",
        "",
        "## Output Summary",
        "",
        f"- all_rows: {checks['all_rows']}",
        f"- deduplicated_rows: {checks['deduplicated_rows']}",
        f"- normal message sensitive content removed rows: {checks['normal_message_sensitive_content_removed_rows']}",
        f"- duplicate removed rows: {checks['duplicate_removed_rows']}",
        f"- phishing rows: {checks['label_counts'].get('phishing', 0)}",
        f"- non_phishing rows: {checks['label_counts'].get('non_phishing', 0)}",
        f"- review_required_rows: {checks['review_required_rows']}",
        f"- known_bad_url_rows: {checks['known_bad_url_rows']}",
        "",
        "## Main Files",
        "",
        "- `clean_messages_dedup.csv`: 학습/분석에 우선 사용할 중복 제거 정리본",
        "- `splits/train.csv`, `splits/validation.csv`, `splits/test.csv`: 그룹 해시 기반 분할",
        "- `sft/train.jsonl`, `sft/validation.jsonl`, `sft/test.jsonl`: instruction 튜닝용 JSONL",
        "- `by_category/*.csv`: 피싱/비피싱 세부 유형별 분리 파일",
        "- `review_required.csv`: 라벨 의미가 불확실해 사람 검수가 필요한 행",
        "- `known_bad_urls.csv`: URL 룩업용 보조 사전",
        "- `reports/sensitive_content_filter_counts.csv`: normal message 정치/선정성 삭제 집계",
        "- `reports/duplicate_filter_counts.csv`: 중복 제거 집계",
        "",
        "## Schema",
        "",
        "| column | meaning |",
        "| --- | --- |",
        "| `label` | `phishing` 또는 `non_phishing` |",
        "| `phishing_type` | 피싱일 때 세부 유형, 아니면 `none` |",
        "| `non_phishing_type` | 비피싱일 때 세부 유형, 아니면 `none` |",
        "| `risk_level` | `low`, `medium`, `high` |",
        "| `masked_text` | 개인정보/URL을 플레이스홀더로 치환한 텍스트 |",
        "| `evidence_tags` | 규칙 기반 위험 신호 태그 |",
        "| `has_url`, `url_count` | URL 원문은 마스킹하고 존재 여부와 개수만 보존 |",
        "| `has_phone`, `phone_count` | 전화번호 원문은 마스킹하고 존재 여부와 개수만 보존 |",
        "| `group_hash` | 중복 제거와 split 누수 방지를 위한 해시 |",
        "| `needs_review` | 사람이 확인해야 하는 약지도 행 여부 |",
        "",
        "## Validation",
        "",
        f"- validation passed: `{checks['passed']}`",
        f"- split_group_leaks: {checks['split_group_leaks']}",
        f"- duplicate_group_hash_rows: {checks['duplicate_group_hash_rows']}",
        f"- remaining email/phone/url prefixes: "
        f"{checks['email_like_remaining']}/"
        f"{checks['phone_like_remaining']}/"
        f"{checks['url_prefix_remaining']}",
        f"- jsonl_errors: {checks['jsonl_errors']}",
        f"- URL/phone feature mismatch rows: "
        f"{checks['url_feature_mismatch_rows']}/{checks['phone_feature_mismatch_rows']}",
        "",
        "## Caveats",
        "",
        "- `lgaidataset.csv`의 원본 class 의미는 확정하지 않았으므로 해당 행 상당수는 "
        "`needs_review=True`로 남겼습니다.",
        "- 피싱 유형은 규칙 기반 약지도 결과이며 최종 정답 라벨이 아닙니다.",
        "- 학습 전 `review_required.csv`에서 최소 표본 검수를 권장합니다.",
        "- 악성 URL에는 네트워크 요청을 보내지 않고 문자열 룩업만 수행했습니다.",
        "- URL과 전화번호가 포함된 메시지는 삭제하지 않고 원문 값만 플레이스홀더로 치환합니다.",
        "- 과도하게 정치적이거나 선정적인 내용은 비피싱 normal message에서만 제외했습니다.",
    ]
    (PREPARED / "DATASET_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_label_maps(checks: dict[str, Any]) -> None:
    label_rows = [{"label": key, "count": value} for key, value in checks["label_counts"].items()]
    phishing_rows = [
        {"phishing_type": key, "count": value}
        for key, value in checks["phishing_type_counts"].items()
    ]
    non_phishing_rows = [
        {"non_phishing_type": key, "count": value}
        for key, value in checks["non_phishing_type_counts"].items()
    ]
    for path, rows, fields in [
        (REPORTS / "label_counts_final.csv", label_rows, ["label", "count"]),
        (REPORTS / "phishing_type_counts_final.csv", phishing_rows, ["phishing_type", "count"]),
        (
            REPORTS / "non_phishing_type_counts_final.csv",
            non_phishing_rows,
            ["non_phishing_type", "count"],
        ),
    ]:
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    checks = validate()
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_json(REPORTS / "preprocessing_validation.json", checks)
    write_validation_markdown(checks)
    write_dataset_card(checks)
    write_label_maps(checks)

    manifest = {
        "name": "aib-security-prepared-dataset",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/finalize_preprocessing.py",
        "validation_passed": checks["passed"],
        "counts": {
            "all_rows": checks["all_rows"],
            "deduplicated_rows": checks["deduplicated_rows"],
            "normal_message_sensitive_content_removed_rows": checks[
                "normal_message_sensitive_content_removed_rows"
            ],
            "duplicate_removed_rows": checks["duplicate_removed_rows"],
            "review_required_rows": checks["review_required_rows"],
            "known_bad_url_rows": checks["known_bad_url_rows"],
            "label_counts": checks["label_counts"],
            "split_counts": checks["split_counts"],
        },
        "schema": REQUIRED_COLUMNS,
        "files": file_manifest(),
    }
    write_json(PREPARED / "manifest.json", manifest)

    print(json.dumps({"passed": checks["passed"], "manifest": str(PREPARED / "manifest.json")}))
    if not checks["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
