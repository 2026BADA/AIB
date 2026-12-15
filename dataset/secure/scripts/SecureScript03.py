"""
[SecureScript03] Secure Script 3/3 -- Audit
역할: interim/ 전체(Prepare+Build 산출물) 검증과 최종 문서화(manifest·DATASET_CARD 갱신 포함)
      + processed/{버전}/ 학습용 jsonl과의 교차 검증(최종 게이트)
포함 검사: 라벨/피싱유형 일관성, 개인정보 잔존, 세부유형 표본부족, split 커버리지,
          url_reputation(raw/url_reputation/)의 신뢰/악성 도메인 중복·상한·상호충돌
관련 문서: README.md의 "Model Card: Secure 플러그인"

실행 위치: 로컬 (GPU 불필요)
입력: dataset/secure/interim/ (SecureScript01+SecureScript02 산출물 전체),
      dataset/secure/processed/1.0/{train,valid,test}.jsonl,
      dataset/secure/raw/url_reputation/
출력: dataset/secure/interim/reports/, dataset/secure/interim/manifest.json
이전 단계: SecureScript02 (Build)
다음 단계: 없음 (최종 게이트, passed: true 확인 후 학습 시작)
사용 모듈: SecureModule01 (ContentFilter)

사용법:
    python SecureScript03.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from SecureModule01 import normal_message_sensitive_content_tags

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))  # 리포지터리 루트
from aib import config  # noqa: E402
INTERIM = ROOT / "interim"
REPORTS = INTERIM / "reports"
PROCESSED = config.data_dir("secure")  # processed/1.0/ (aib/config.py DATA_VERSION)
QUEUE_DIR = INTERIM / "review_queues"
URL_REPUTATION = ROOT / "raw" / "url_reputation"

RAW_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RAW_PHONE_RE = re.compile(r"01[016789]-?\d{3,4}-?\d{4}")
RAW_URL_RE = re.compile(r"(?i)(?:https?://|hxxps?://|www\.)")
REQUIRED_SPLITS = ("train", "validation", "test")
# split(내부 로직/interim 파일명은 "validation")과 basic(train.jsonl/valid.jsonl)를
# 통일하기 위해 processed/ 출력 파일명만 "valid"로 매핑한다 (SecureScript02와 동일 규칙).
PROCESSED_SPLIT_FILENAMES = {"train": "train", "validation": "valid", "test": "test"}
MIN_EVALUABLE_TYPE_ROWS = 10
STRONG_PHISHING_EVIDENCE_RE = re.compile(
    r"(?:^|\|)(?:known_bad_url|credential_request|personal_information_request|"
    r"family_impersonation|gift_card_request|remote_access_app_request)(?:\||$)"
)
TRIAGE_COLUMNS = [
    "review_priority",
    "triage_bucket",
    "suggested_label",
    "suggested_type",
    "suggested_training_action",
    "triage_reason",
]

SFT_KEYS = {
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

PREPARED_REQUIRED_COLUMNS = [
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


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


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
                if not SFT_KEYS.issubset(item):
                    errors += 1
            except json.JSONDecodeError:
                errors += 1
    return count, errors


def file_manifest(base: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        rows.append(
            {
                "path": path.relative_to(base).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# interim/ Prepare 산출물 검증 + 라벨 리포트 생성
# (구 FinalizePreprocessing.py를 흡수. 별도 스크립트로 먼저 돌려둘 필요 없이
#  이 스크립트 한 번 실행으로 interim 검증과 문서화까지 끝난다.)
# ---------------------------------------------------------------------------


def validate_prepared() -> dict[str, Any]:
    clean_all = read_csv(INTERIM / "clean_messages_all.csv")
    dedup = read_csv(INTERIM / "clean_messages_dedup.csv")
    review = read_csv(INTERIM / "review_required.csv")
    known_bad = read_csv(INTERIM / "known_bad_urls.csv")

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

    missing_columns = [
        column for column in PREPARED_REQUIRED_COLUMNS if column not in dedup.columns
    ]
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
        "duplicate_group_hash_rows": int(dedup["group_hash"].duplicated().sum()),
        "split_group_leaks": split_group_leaks,
        "email_like_remaining": int(masked_text.str.contains(RAW_EMAIL_RE).sum()),
        "phone_like_remaining": int(masked_text.str.contains(RAW_PHONE_RE).sum()),
        "url_prefix_remaining": int(masked_text.str.contains(RAW_URL_RE).sum()),
        "url_feature_mismatch_rows": int(url_feature_mismatch.sum()),
        "phone_feature_mismatch_rows": int(phone_feature_mismatch.sum()),
        "rows_with_url": int(bool_series(dedup["has_url"]).sum()),
        "rows_with_phone": int(bool_series(dedup["has_phone"]).sum()),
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
            checks["review_required_rows"] == checks["needs_review_rows_from_flag"],
        ]
    )
    return checks


def write_prepared_validation_markdown(checks: dict[str, Any]) -> None:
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
    (REPORTS / "preprocessing_validation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_prepared_dataset_card(checks: dict[str, Any]) -> None:
    lines = [
        "# AIB Secure Prepared Dataset",
        "",
        "이 데이터셋은 `raw/`의 원본 문자/URL 데이터를 전처리해 만든 "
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
        "- `raw/smishing/KOR_phishing_data_raw.csv`",
        "- `raw/smishing/lgaidataset.csv`",
        "- `raw/smishing/SMSSmishCollection.txt`",
        "- `raw/phishing_url/*.csv` URL 보조 사전",
        "- `raw/url_reputation/*.csv` 신뢰/악성 도메인 참고 목록 (수동 큐레이션)",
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
        "- `clean_messages_dedup.csv`: 학습/분석에 우선 사용할 중복 제거 정리본 (SecureScript02 입력)",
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
    (INTERIM / "PREPARED_DATASET_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_prepared_label_maps(checks: dict[str, Any]) -> None:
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
        (REPORTS / "label_counts_prepared.csv", label_rows, ["label", "count"]),
        (
            REPORTS / "phishing_type_counts_prepared.csv",
            phishing_rows,
            ["phishing_type", "count"],
        ),
        (
            REPORTS / "non_phishing_type_counts_prepared.csv",
            non_phishing_rows,
            ["non_phishing_type", "count"],
        ),
    ]:
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def write_prepared_reports(checks: dict[str, Any]) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "preprocessing_validation.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_prepared_validation_markdown(checks)
    write_prepared_dataset_card(checks)
    write_prepared_label_maps(checks)


# ---------------------------------------------------------------------------
# processed/ 최종 산출물 + interim/-processed/ 교차 검증
# ---------------------------------------------------------------------------


def contact_feature_errors(frame: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    for _, row in frame.iterrows():
        text = str(row["masked_text"])
        url_count = int(row["url_count"])
        phone_count = int(row["phone_count"])
        if bool_value(row["has_url"]) != (url_count > 0):
            errors.append(str(row["id"]))
            continue
        if bool_value(row["has_phone"]) != (phone_count > 0):
            errors.append(str(row["id"]))
            continue
        if len(re.findall(r"<(?:KNOWN_BAD_)?URL>", text)) != url_count:
            errors.append(str(row["id"]))
            continue
        if text.count("<PHONE>") != phone_count:
            errors.append(str(row["id"]))
    return errors


def label_type_errors(frame: pd.DataFrame) -> list[str]:
    phishing = frame["label"] == "phishing"
    invalid = (
        (phishing & (frame["phishing_type"] == "none"))
        | (phishing & (frame["non_phishing_type"] != "none"))
        | (~phishing & (frame["phishing_type"] != "none"))
        | (~phishing & (frame["non_phishing_type"] == "none"))
    )
    return frame.loc[invalid, "id"].tolist()


def validate_sft(
    splits_dir: Path,
    sft_dir: Path,
    expected: pd.DataFrame,
) -> dict[str, Any]:
    errors: list[str] = []
    counts: dict[str, int] = {}
    expected_by_split = {
        split: expected.loc[expected["split"] == split].reset_index(drop=True)
        for split in ["train", "validation", "test"]
    }
    for split, split_frame in expected_by_split.items():
        csv_frame = read_csv(splits_dir / f"{split}.csv")
        json_rows: list[dict[str, Any]] = []
        with (sft_dir / f"{PROCESSED_SPLIT_FILENAMES[split]}.jsonl").open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    json_rows.append(json.loads(line))
                except json.JSONDecodeError:
                    errors.append(f"{split}:invalid_json:{line_number}")
        counts[split] = len(json_rows)
        if csv_frame["id"].tolist() != split_frame["id"].tolist():
            errors.append(f"{split}:split_csv_ids")
        if len(json_rows) != len(split_frame):
            errors.append(f"{split}:jsonl_count")
            continue
        for index, (item, (_, source)) in enumerate(zip(json_rows, split_frame.iterrows())):
            if not SFT_KEYS.issubset(item):
                errors.append(f"{split}:missing_keys:{index}")
                continue
            comparisons = {
                "input": source["masked_text"],
                "label": source["label"],
                "phishing_type": source["phishing_type"],
                "non_phishing_type": source["non_phishing_type"],
                "has_url": source["has_url"],
                "url_count": source["url_count"],
                "has_phone": source["has_phone"],
                "phone_count": source["phone_count"],
                "known_bad_url_match": source["known_bad_url_match"],
            }
            if any(str(item[key]) != str(value) for key, value in comparisons.items()):
                errors.append(f"{split}:row_mismatch:{index}")
    return {"passed": not errors, "counts": counts, "errors": errors[:100]}


def validate_categories(train_ready: pd.DataFrame) -> dict[str, Any]:
    expected: dict[str, set[str]] = {}
    for _, row in train_ready.iterrows():
        if row["label"] == "phishing":
            category = f"phishing_{row['phishing_type']}"
        else:
            category = f"non_phishing_{row['non_phishing_type']}"
        expected.setdefault(category, set()).add(str(row["id"]))
    actual: dict[str, set[str]] = {}
    for path in sorted((INTERIM / "by_category").glob("*.csv")):
        actual[path.stem] = set(read_csv(path)["id"])
    errors = sorted(
        category
        for category in set(expected) | set(actual)
        if expected.get(category, set()) != actual.get(category, set())
    )
    return {"passed": not errors, "category_count": len(actual), "errors": errors}


def audit(prepared_checks: dict[str, Any]) -> dict[str, Any]:
    prepared = read_csv(INTERIM / "clean_messages_dedup.csv")
    final_all = read_csv(INTERIM / "messages_all.csv")
    train_ready = read_csv(INTERIM / "messages_train_ready.csv")
    manual_review = read_csv(INTERIM / "manual_review_required.csv")
    excluded = read_csv(INTERIM / "excluded_from_training.csv")

    final_validation = json.loads(
        (REPORTS / "final_validation.json").read_text(encoding="utf-8")
    )

    trusted_domains = read_csv(URL_REPUTATION / "trusted_candidate_domains.csv")
    untrusted_urls = read_csv(URL_REPUTATION / "known_untrusted_urls.csv")
    trusted_domain_set = set(trusted_domains["domain"])
    untrusted_domain_set = {
        domain for domain in untrusted_urls["domain"] if str(domain).strip()
    }
    reputation_overlap = sorted(trusted_domain_set & untrusted_domain_set)

    partition_ids = [set(frame["id"]) for frame in [train_ready, manual_review, excluded]]
    partition_disjoint = all(
        not partition_ids[left] & partition_ids[right]
        for left in range(len(partition_ids))
        for right in range(left + 1, len(partition_ids))
    )
    partition_complete = set().union(*partition_ids) == set(final_all["id"])

    raw_text = final_all["masked_text"].fillna("")
    sensitive_hits = [
        str(row["id"])
        for _, row in train_ready.iterrows()
        if normal_message_sensitive_content_tags(
            label=row["label"],
            non_phishing_type=row["non_phishing_type"],
            text=row["masked_text"],
        )
    ]
    evidence = train_ready["evidence_tags"].fillna("")
    phishing_mask = train_ready["label"].eq("phishing")
    anti_warning_mask = evidence.str.contains(
        r"(?:^|\|)anti_phishing_warning(?:\||$)", regex=True
    ) & ~evidence.str.contains(r"(?:^|\|)known_bad_url(?:\||$)", regex=True)

    def is_ad_only(row: pd.Series) -> bool:
        tags = {tag for tag in str(row["evidence_tags"]).split("|") if tag}
        baseline = (
            row["label"] == "phishing"
            and "spam_ad" in tags
            and not bool_value(row["has_url"])
            and not bool_value(row["known_bad_url_match"])
            and not bool(STRONG_PHISHING_EVIDENCE_RE.search(str(row["evidence_tags"])))
        )
        if not baseline:
            return False
        if row["source_file"] == "SMSSmishCollection.txt":
            return True
        return "gambling_ad" in tags

    ad_only_mask = train_ready.apply(is_ad_only, axis=1)
    anti_warning_phishing_ids = train_ready.loc[
        phishing_mask & anti_warning_mask, "id"
    ].tolist()
    ad_only_phishing_ids = train_ready.loc[ad_only_mask, "id"].tolist()
    phishing = train_ready.loc[phishing_mask]
    phishing_type_counts = phishing["phishing_type"].value_counts().to_dict()
    sparse_phishing_types = {
        phishing_type: int(count)
        for phishing_type, count in phishing_type_counts.items()
        if phishing_type != "general_phishing" and count < MIN_EVALUABLE_TYPE_ROWS
    }
    phishing_type_split_gaps: dict[str, list[str]] = {}
    for phishing_type, group in phishing.groupby("phishing_type"):
        present = set(group["split"])
        missing = [split for split in REQUIRED_SPLITS if split not in present]
        if missing:
            phishing_type_split_gaps[str(phishing_type)] = missing

    label_errors = label_type_errors(final_all)
    contact_errors = contact_feature_errors(final_all)
    final_sft = validate_sft(INTERIM / "splits", PROCESSED, train_ready)
    categories = validate_categories(train_ready)

    triage_columns_present = all(column in manual_review.columns for column in TRIAGE_COLUMNS)
    triage_queues_partition_manual = True
    queue_sets = []
    for priority in ["P0", "P1", "P2"]:
        queue_path = QUEUE_DIR / f"{priority}_queue.csv"
        if not queue_path.exists():
            triage_queues_partition_manual = False
            continue
        queue_sets.append(set(read_csv(queue_path)["id"]))
    if len(queue_sets) == 3:
        queue_union = set().union(*queue_sets)
        queue_overlap = sum(
            len(queue_sets[left] & queue_sets[right])
            for left in range(len(queue_sets))
            for right in range(left + 1, len(queue_sets))
        )
        triage_queues_partition_manual = (
            triage_queues_partition_manual
            and queue_union == set(manual_review["id"])
            and queue_overlap == 0
        )

    split_sets = {
        split: set(train_ready.loc[train_ready["split"] == split, "group_hash"])
        for split in ["train", "validation", "test"]
    }
    split_overlap = sum(
        len(split_sets[left] & split_sets[right])
        for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]
    )

    checks = {
        "prepared_validation_passed": bool(prepared_checks.get("passed")),
        "final_validation_passed": bool(final_validation.get("passed")),
        "prepared_id_unique": not prepared["id"].duplicated().any(),
        "final_all_id_unique": not final_all["id"].duplicated().any(),
        "train_ready_id_unique": not train_ready["id"].duplicated().any(),
        "prepared_group_hash_unique": not prepared["group_hash"].duplicated().any(),
        "final_group_hash_unique": not final_all["group_hash"].duplicated().any(),
        "partition_disjoint": partition_disjoint,
        "partition_complete": partition_complete,
        "split_group_overlap_zero": split_overlap == 0,
        "label_type_consistent": not label_errors,
        "contact_features_consistent": not contact_errors,
        "normal_message_sensitive_content_absent": not sensitive_hits,
        "anti_phishing_warning_not_labeled_phishing": not anti_warning_phishing_ids,
        "ad_only_rows_not_labeled_phishing": not ad_only_phishing_ids,
        "no_sparse_phishing_types": not sparse_phishing_types,
        "phishing_types_cover_all_splits": not phishing_type_split_gaps,
        "raw_email_absent": not raw_text.str.contains(RAW_EMAIL_RE).any(),
        "raw_phone_absent": not raw_text.str.contains(RAW_PHONE_RE).any(),
        "raw_url_prefix_absent": not raw_text.str.contains(RAW_URL_RE).any(),
        "final_sft_consistent": final_sft["passed"],
        "category_files_consistent": categories["passed"],
        "manual_review_triage_columns_present": triage_columns_present,
        "manual_review_queues_partition_manual": triage_queues_partition_manual,
        "trusted_candidate_count_capped": 0 < len(trusted_domains) <= 10_000,
        "trusted_candidate_domains_unique": not trusted_domains["domain"].duplicated().any(),
        "known_untrusted_urls_unique": not untrusted_urls["url"].duplicated().any(),
        "trusted_untrusted_exact_domain_overlap_zero": not reputation_overlap,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return {
        "passed": not failures,
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "prepared_rows": len(prepared),
            "final_all_rows": len(final_all),
            "training_ready_rows": len(train_ready),
            "manual_review_rows": len(manual_review),
            "excluded_rows": len(excluded),
            "phishing_rows": int((train_ready["label"] == "phishing").sum()),
            "non_phishing_rows": int((train_ready["label"] == "non_phishing").sum()),
            "rows_with_url": int(train_ready["has_url"].map(bool_value).sum()),
            "rows_with_phone": int(train_ready["has_phone"].map(bool_value).sum()),
            "split_group_overlap": split_overlap,
            "trusted_candidate_domains": len(trusted_domains),
            "known_untrusted_urls": len(untrusted_urls),
            "trusted_untrusted_exact_domain_overlap": len(reputation_overlap),
        },
        "checks": checks,
        "failures": failures,
        "details": {
            "final_sft": final_sft,
            "categories": categories,
            "label_type_error_examples": label_errors[:20],
            "contact_feature_error_examples": contact_errors[:20],
            "sensitive_content_error_examples": sensitive_hits[:20],
            "anti_warning_phishing_examples": anti_warning_phishing_ids[:20],
            "ad_only_phishing_examples": ad_only_phishing_ids[:20],
            "sparse_phishing_types": sparse_phishing_types,
            "phishing_type_split_gaps": phishing_type_split_gaps,
            "trusted_untrusted_overlap_examples": reputation_overlap[:20],
        },
    }


def write_reports(result: dict[str, Any]) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "comprehensive_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Comprehensive Dataset Audit",
        "",
        f"- passed: `{result['passed']}`",
        f"- audited_at: `{result['audited_at']}`",
        "",
        "## Counts",
    ]
    for name, value in result["counts"].items():
        lines.append(f"- {name}: {value}")
    lines.extend(["", "## Checks"])
    for name, passed in result["checks"].items():
        lines.append(f"- {name}: `{passed}`")
    lines.extend(["", "## Failures"])
    if result["failures"]:
        for failure in result["failures"]:
            lines.append(f"- {failure}")
    else:
        lines.append("- none")
    (REPORTS / "comprehensive_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_interim_manifest(prepared_checks: dict[str, Any], result: dict[str, Any]) -> None:
    manifest = {
        "name": "AIB-Secure-dataset",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": "dataset/secure/scripts/SecureScript03.py",
        "prepared_validation_passed": prepared_checks["passed"],
        "comprehensive_audit_passed": result["passed"],
        "counts": result["counts"],
        "files": file_manifest(INTERIM),
    }
    (INTERIM / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    prepared_checks = validate_prepared()
    write_prepared_reports(prepared_checks)

    result = audit(prepared_checks)
    write_reports(result)
    write_interim_manifest(prepared_checks, result)

    print(
        json.dumps(
            {
                "prepared_passed": prepared_checks["passed"],
                "passed": result["passed"],
                "failures": result["failures"],
                "report": str(REPORTS / "comprehensive_audit.json"),
            },
            ensure_ascii=False,
        )
    )
    if not prepared_checks["passed"] or not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
