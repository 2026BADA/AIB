# AIB Final Fine-Tuning Dataset

`final_dataset/`은 `prepared_dataset/`의 약지도 결과를 표본 검수 정책으로 다시 정리한
파인튜닝 기준 데이터셋입니다. 첫 학습에는 이 디렉터리의 `sft/*.jsonl`을 사용합니다.

## Output Summary

- total_reviewed_rows: 57268
- training_ready_rows: 51997
- phishing rows: 2270
- non_phishing rows: 49727
- manual_review_required_rows: 5154
- excluded_rows: 117
- corrected_label_or_type_rows: 5330

## Main Files

- `final_messages_train_ready.csv`: 학습 포함 확정 행
- `manual_review_required.csv`: 낮은 신뢰도 또는 의도 불명 행
- `excluded_from_training.csv`: 문자 도메인과 거리가 있어 학습 제외한 행
- `splits/train.csv`, `splits/validation.csv`, `splits/test.csv`: 그룹 해시 기반 분할
- `sft/train.jsonl`, `sft/validation.jsonl`, `sft/test.jsonl`: instruction 튜닝용 JSONL
- `by_category/*.csv`: 최종 라벨/유형별 CSV
- `reports/final_validation.md`: 검증 결과와 적용 정책

## Label Policy

- 피싱 라벨은 사칭/탈취/URL 유도 같은 행동 근거가 명확한 경우에만 유지합니다.
- 광고성 스팸은 `non_phishing / spam_ad`로 분리해 위험 판정과 혼동하지 않습니다.
- URL만 있고 사칭/탈취 목적이 불명확한 행은 수동 검토 대상으로 제외했습니다.
- 일반 댓글/사회문장 계열은 비피싱이더라도 SMS 파인튜닝 음성 예시로는 제외했습니다.

## Validation

- validation passed: `True`
- split_group_leaks: 0
- duplicate_group_hash_rows: 0
- low_confidence_included_count: 0
- known_bad_url_non_phishing_included_count: 0
- jsonl_errors: {'train': 0, 'validation': 0, 'test': 0}
