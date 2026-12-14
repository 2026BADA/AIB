# URL Reputation Lists

- `trusted_candidate_domains.csv`: `datasets/top-1m.csv` 기반 상위 도메인 후보 목록
- `known_untrusted_urls.csv`: KISA 피싱 URL과 불법 스팸 URL의 정규화·중복 제거 통합 목록

## Important

`trusted_candidate`는 인기도 기반 후보이며 절대적인 안전 보증이나 allowlist가 아닙니다.
원천 전체를 신뢰 처리하지 않고 상위 10,000개 후보로 제한했습니다.
실제 차단·허용 판단에는 최신 위협 인텔리전스, 인증서, 리디렉션, 경로 단위 검증을 함께 사용해야 합니다.
위험 목록과 도메인이 정확히 일치하는 후보는 신뢰 후보에서 제외했습니다.

- trusted_candidate_domains: 10000
- known_untrusted_urls: 18109
- exact_domain_overlaps_removed: 8
