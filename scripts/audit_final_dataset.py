from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from content_filters import normal_message_sensitive_content_tags

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "prepared_dataset"
FINAL = ROOT / "final_dataset"
REPORTS = FINAL / "reports"
QUEUE_DIR = FINAL / "review_queues"
URL_REPUTATION = FINAL / "url_reputation"

RAW_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RAW_PHONE_RE = re.compile(r"01[016789]-?\d{3,4}-?\d{4}")
RAW_URL_RE = re.compile(r"(?i)(?:https?://|hxxps?://|www\.)")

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
REQUIRED_SPLITS = ("train", "validation", "test")
MIN_EVALUABLE_TYPE_ROWS = 10
STRONG_PHISHING_EVIDENCE_RE = re.compile(
    r"(?:^|\|)(?:known_bad_url|credential_request|personal_information_request|"
    r"family_impersonation|gift_card_request|remote_access_app_request)(?:\||$)"
)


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


def verify_manifest(base: Path, allowed_unlisted: set[str] | None = None) -> dict[str, Any]:
    manifest_path = base / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {item["path"]: item for item in manifest.get("files", [])}
    actual = {
        path.relative_to(base).as_posix(): path
        for path in base.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    missing = sorted(set(entries) - set(actual))
    allowed_unlisted = allowed_unlisted or set()
    unlisted = sorted((set(actual) - set(entries)) - allowed_unlisted)
    mismatched = sorted(
        rel
        for rel in set(entries) & set(actual)
        if int(entries[rel]["bytes"]) != actual[rel].stat().st_size
        or entries[rel]["sha256"] != sha256_file(actual[rel])
    )
    return {
        "passed": not missing and not unlisted and not mismatched,
        "missing_files": missing,
        "unlisted_files": unlisted,
        "hash_or_size_mismatches": mismatched,
    }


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
    dataset_dir: Path,
    expected: pd.DataFrame,
) -> dict[str, Any]:
    errors: list[str] = []
    counts: dict[str, int] = {}
    expected_by_split = {
        split: expected.loc[expected["split"] == split].reset_index(drop=True)
        for split in ["train", "validation", "test"]
    }
    for split, split_frame in expected_by_split.items():
        csv_frame = read_csv(dataset_dir / "splits" / f"{split}.csv")
        json_rows: list[dict[str, Any]] = []
        with (dataset_dir / "sft" / f"{split}.jsonl").open("r", encoding="utf-8") as file:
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
    for path in sorted((FINAL / "by_category").glob("*.csv")):
        actual[path.stem] = set(read_csv(path)["id"])
    errors = sorted(
        category
        for category in set(expected) | set(actual)
        if expected.get(category, set()) != actual.get(category, set())
    )
    return {"passed": not errors, "category_count": len(actual), "errors": errors}


def audit() -> dict[str, Any]:
    prepared = read_csv(PREPARED / "clean_messages_dedup.csv")
    final_all = read_csv(FINAL / "final_messages_all.csv")
    train_ready = read_csv(FINAL / "final_messages_train_ready.csv")
    manual_review = read_csv(FINAL / "manual_review_required.csv")
    excluded = read_csv(FINAL / "excluded_from_training.csv")

    prepared_validation = json.loads(
        (PREPARED / "reports" / "preprocessing_validation.json").read_text(encoding="utf-8")
    )
    final_validation = json.loads(
        (FINAL / "reports" / "final_validation.json").read_text(encoding="utf-8")
    )
    prepared_manifest = verify_manifest(PREPARED)
    triage_generated_paths = {
        path.relative_to(FINAL).as_posix()
        for path in [
            FINAL / "manual_review_triage.csv",
            REPORTS / "manual_review_triage.json",
            REPORTS / "manual_review_triage.md",
        ]
        if path.exists()
    }
    triage_generated_paths.update(
        path.relative_to(FINAL).as_posix()
        for path in QUEUE_DIR.glob("*.csv")
        if path.is_file()
    )
    final_manifest = verify_manifest(FINAL, allowed_unlisted=triage_generated_paths)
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
    prepared_sft = validate_sft(PREPARED, prepared)
    final_sft = validate_sft(FINAL, train_ready)
    categories = validate_categories(train_ready)
    triage_path = FINAL / "manual_review_triage.csv"
    triage_present = triage_path.exists()
    triage_ids_match = True
    triage_queues_partition_manual = True
    if triage_present:
        triage_frame = read_csv(triage_path)
        triage_ids_match = set(triage_frame["id"]) == set(manual_review["id"])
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
        "prepared_validation_passed": bool(prepared_validation.get("passed")),
        "final_validation_passed": bool(final_validation.get("passed")),
        "prepared_manifest_integrity": prepared_manifest["passed"],
        "final_manifest_integrity_before_audit": final_manifest["passed"],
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
        "prepared_sft_consistent": prepared_sft["passed"],
        "final_sft_consistent": final_sft["passed"],
        "category_files_consistent": categories["passed"],
        "manual_review_triage_consistent": triage_ids_match,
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
            "manual_review_triage_rows": len(read_csv(triage_path)) if triage_present else 0,
            "trusted_candidate_domains": len(trusted_domains),
            "known_untrusted_urls": len(untrusted_urls),
            "trusted_untrusted_exact_domain_overlap": len(reputation_overlap),
        },
        "checks": checks,
        "failures": failures,
        "details": {
            "prepared_manifest": prepared_manifest,
            "final_manifest_before_audit": final_manifest,
            "prepared_sft": prepared_sft,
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


def refresh_final_manifest(result: dict[str, Any]) -> None:
    path = FINAL / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["comprehensive_audit_passed"] = result["passed"]
    manifest["audited_at"] = result["audited_at"]
    manifest["files"] = file_manifest(FINAL)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    result = audit()
    write_reports(result)
    refresh_final_manifest(result)
    final_manifest = verify_manifest(FINAL)
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "failures": result["failures"],
                "final_manifest_verified": final_manifest["passed"],
                "report": str(REPORTS / "comprehensive_audit.json"),
            },
            ensure_ascii=False,
        )
    )
    if not result["passed"] or not final_manifest["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
