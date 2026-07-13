# Comprehensive Dataset Audit

- passed: `True`
- audited_at: `2026-07-13T11:54:31.017919+00:00`

## Counts
- prepared_rows: 55470
- final_all_rows: 55470
- training_ready_rows: 50217
- manual_review_rows: 5149
- excluded_rows: 104
- phishing_rows: 2180
- non_phishing_rows: 48037
- rows_with_url: 1194
- rows_with_phone: 1674
- split_group_overlap: 0
- manual_review_triage_rows: 5149
- trusted_candidate_domains: 10000
- known_untrusted_urls: 18109
- trusted_untrusted_exact_domain_overlap: 0

## Checks
- prepared_validation_passed: `True`
- final_validation_passed: `True`
- prepared_manifest_integrity: `True`
- final_manifest_integrity_before_audit: `True`
- prepared_id_unique: `True`
- final_all_id_unique: `True`
- train_ready_id_unique: `True`
- prepared_group_hash_unique: `True`
- final_group_hash_unique: `True`
- partition_disjoint: `True`
- partition_complete: `True`
- split_group_overlap_zero: `True`
- label_type_consistent: `True`
- contact_features_consistent: `True`
- normal_message_sensitive_content_absent: `True`
- anti_phishing_warning_not_labeled_phishing: `True`
- ad_only_rows_not_labeled_phishing: `True`
- no_sparse_phishing_types: `True`
- phishing_types_cover_all_splits: `True`
- raw_email_absent: `True`
- raw_phone_absent: `True`
- raw_url_prefix_absent: `True`
- prepared_sft_consistent: `True`
- final_sft_consistent: `True`
- category_files_consistent: `True`
- manual_review_triage_consistent: `True`
- manual_review_queues_partition_manual: `True`
- trusted_candidate_count_capped: `True`
- trusted_candidate_domains_unique: `True`
- known_untrusted_urls_unique: `True`
- trusted_untrusted_exact_domain_overlap_zero: `True`

## Failures
- none
