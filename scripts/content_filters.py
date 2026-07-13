from __future__ import annotations

import re
from collections import Counter

POLITICAL_CONTENT_RE = re.compile(
    r"더불어민주당|국민의힘|민주당|새누리당|자유한국당|정의당|"
    r"대선|총선|선거|투표|대통령|국회의원|청와대|정당|"
    r"이재명|윤석열|문재인|박근혜|김건희|한동훈|조국|조윤선|"
    r"트럼프|바이든|시진핑|푸틴|탄핵|헌재|헌법재판소|국민\s*담화|"
    r"헬조선|헬조센|닭년|종북|북한|좌파|우파|"
    r"(?<![가-힣])보수(?![가-힣])|(?<![가-힣])진보(?![가-힣])"
)

EXPLICIT_OR_SEXUAL_CONTENT_RE = re.compile(
    r"19\s*금|성인\s*(인증|방송|사이트|용품|몰|콘텐츠|채팅|영화)|"
    r"야동|섹스|음란|성관계|원나잇|성매매|성매수|조건\s*만남|조건녀|"
    r"오피\b|키스방|룸\s*싸롱|유흥업소|출장\s*마사지|폰섹|"
    r"폰팅|성인\s*채팅|만남\s*알선|애인\s*대행|몰카|porn|\bsex\b|"
    r"adult\s*(site|chat|content)",
    re.IGNORECASE,
)


def sensitive_content_tags(text: object) -> list[str]:
    value = str(text)
    tags: list[str] = []
    if POLITICAL_CONTENT_RE.search(value):
        tags.append("political_content")
    if EXPLICIT_OR_SEXUAL_CONTENT_RE.search(value):
        tags.append("explicit_or_sexual_content")
    return tags


def normal_message_sensitive_content_tags(
    *,
    label: object,
    non_phishing_type: object,
    text: object,
) -> list[str]:
    if str(label) != "non_phishing":
        return []
    if str(non_phishing_type) != "normal_message":
        return []
    return sensitive_content_tags(text)


def sensitive_content_counts(texts: list[object]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for text in texts:
        tags = sensitive_content_tags(text)
        if not tags:
            continue
        counter.update(tags)
        counter["any_sensitive_content"] += 1
    return dict(counter)
