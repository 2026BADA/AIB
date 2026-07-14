# Final Dataset Validation

표본 검수에서 확인한 라벨 정책을 전체 `needs_review=True` 행에 확장 적용해
파인튜닝에 바로 쓰기 어려운 행을 분리했습니다.

- passed: `True`
- source_rows: 55470
- trusted_candidate_domains: 10000
- known_untrusted_urls: 18109
- normal_message_sensitive_content_deleted_rows: 0
- all_rows: 55470
- training_ready_rows: 50217
- manual_review_required_rows: 5149
- excluded_rows: 104
- corrected_label_or_type_rows: 1476
- all_duplicate_group_hash_rows: 0
- duplicate_group_hash_rows: 0
- split_group_leaks: 0
- label_type_error_count: 0
- low_confidence_included_count: 0
- source_label_1_included_count: 0
- known_bad_url_non_phishing_included_count: 0
- contact_feature_error_count: 0
- normal_message_sensitive_content_included_count: 0
- semantic_correction_count: 90
- taxonomy_consolidation_count: 11
- split_adjustment_count: 0
- anti_phishing_warning_included_count: 0
- ad_only_phishing_included_count: 0
- sparse_phishing_types: {}
- phishing_type_split_gaps: {}

## Training Status
- include: 50217
- manual_review: 5149
- exclude: 104

## Normal Message Sensitive Content Filter
- applied only after final label/type resolution
- deletion target: `non_phishing / normal_message`
- no additional normal_message sensitive rows found in prepared input

## Label Counts
- phishing: 2180
- non_phishing: 48037

## Split Counts
- train: 40222
- validation: 4993
- test: 5002

## Review Policy
- manual review rows keep the base label/type in canonical fields; rule suggestions are stored in `review_recommended_label` and `review_recommended_type`
- `fix_label_or_keep_phishing`, `fix_type_or_keep_non_phishing`, `keep_non_phishing`만 학습 포함
- `manual_review_needed`는 `manual_review_required.csv`로 격리
- `source_label=1`의 일반 댓글/사회문장 계열은 도메인 불일치로 학습 제외
- `source_label=2`는 혼합 의심 라벨로 보고 세부 규칙이 확정한 행만 포함
- `source_label=3`은 URL 유도 배송 사칭과 정상 배송 알림을 분리
- known-bad URL과 비피싱 결론이 충돌하는 행은 수동 검토 대상으로 제외
- URL과 전화번호 메시지는 보존하고 원문 값만 마스킹하며 존재 여부와 개수를 유지
- 과도하게 정치적이거나 선정적인 내용은 비피싱 normal message에서만 삭제
- 피싱 예방 안내와 직접 탈취 근거가 없는 광고성 스팸은 비피싱으로 교정
- 10개 미만 희소 피싱 유형은 general_phishing으로 통합하고 각 유형을 세 분할에 배치
