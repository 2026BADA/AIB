파인튜닝 프로젝트

피싱 데이터를 학습시켜 미리 피싱인지 확인할 수 있게 하는 챗봇 제작

학습 실행 순서와 QLoRA 기본값, 평가 기준은 `TRAINING.md`에 정리되어 있다.

## 데이터 전처리

최종 파인튜닝 기준 데이터셋은 `final_dataset/`에 있다.
`prepared_dataset/`은 원본 전처리와 표본 검수 추적을 위한 중간 산출물이다.

재생성:

```bash
python scripts/prepare_clean_dataset.py
python scripts/finalize_preprocessing.py
python scripts/review_needs_review_samples.py
python scripts/build_final_dataset.py
python scripts/triage_manual_review.py
python scripts/audit_final_dataset.py
```

주요 파일:

- `final_dataset/final_messages_train_ready.csv`: 검수 정책 적용 후 학습 포함 확정 행
- `final_dataset/sft/train.jsonl`: 파인튜닝용 train JSONL
- `final_dataset/sft/validation.jsonl`: 파인튜닝용 validation JSONL
- `final_dataset/sft/test.jsonl`: 평가용 test JSONL
- `final_dataset/by_category/`: 최종 피싱/비피싱 유형별 CSV
- `final_dataset/manual_review_required.csv`: 신뢰도가 낮거나 의도 판정이 불명확해 학습에서 제외한 행
- `final_dataset/manual_review_triage.csv`: 수동 검토 행의 우선순위와 권장 결정
- `final_dataset/excluded_from_training.csv`: SMS 도메인과 거리가 있어 학습에서 제외한 행
- `final_dataset/DATASET_CARD.md`: 최종 데이터셋 설명서
- `final_dataset/manifest.json`: 최종 파일 해시와 검증 결과
- `final_dataset/reports/comprehensive_audit.md`: 전체 데이터셋 교차 검증 결과
- `prepared_dataset/clean_messages_dedup.csv`: 중복 제거된 중간 정리본
- `prepared_dataset/review_required.csv`: 사람이 검수해야 하는 행
- `prepared_dataset/needs_review_sample_review.csv`: `needs_review=True` 표본 검수 결과

최종 학습셋은 개인정보와 URL을 마스킹한 `masked_text` 중심으로 사용한다.
URL이나 전화번호가 포함된 메시지는 삭제하지 않는다. 실제 값만 `<URL>`,
`<KNOWN_BAD_URL>`, `<PHONE>`으로 치환하고 `has_url`, `url_count`,
`has_phone`, `phone_count`, `known_bad_url_match` 특징을 보존한다.
표본 검수에서 확인된 혼합 라벨은 피싱 세부 유형, 광고성 스팸, 정상 알림,
수동 검토 대상으로 분리했으며, 낮은 신뢰도 행은 첫 학습용 SFT에서 제외했다.
중복 메시지는 `group_hash` 기준으로 제거한다.
과도하게 정치적이거나 선정적인 내용은 피싱 샘플 보존을 위해
`non_phishing / normal_message`에서만 삭제한다.
