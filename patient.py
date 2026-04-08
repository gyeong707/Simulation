from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from utils.paths import DEFAULT_SYMPTOM_PROFILE_PATH

_PROFILE_PATH = DEFAULT_SYMPTOM_PROFILE_PATH


def _load_profile() -> dict: # load symptom profile 
    if not _PROFILE_PATH.is_file():
        raise FileNotFoundError(
            f"symptom_profile.json not found: {_PROFILE_PATH}"
        )
    with open(_PROFILE_PATH, encoding="utf-8") as f:
        return json.load(f)


def _skip_value(val: object) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and val.strip() in ("", "-"):
        return True
    return False


_SUB_MARK = "▸"


def _section_lines(pairs: list[tuple[str, str | None]]) -> list[str]:
    lines: list[str] = []
    for label, val in pairs:
        if val is None or _skip_value(val) or isinstance(val, (dict, list)):
            continue
        lines.append(f"- {label}: {val}")
    return lines


def _append_sub(out: list[str], title: str, lines: list[str]) -> None:
    if not lines:
        return
    out.append(f"{_SUB_MARK} {title}")
    out.extend(lines)


def _format_associated_symptoms(assoc: dict) -> list[str]:
    """associated_symptoms만 텍스트 줄로 변환 (순서: 소화·갑상샘 등 → 정신 마지막)."""
    lines: list[str] = []
    order = ("소화", "갑상샘", "정신")
    seen: set[str] = set()
    keys_ordered: list[str] = []
    for k in order:
        if k in assoc:
            keys_ordered.append(k)
            seen.add(k)
    keys_ordered.extend(k for k in assoc if k not in seen)

    for k in keys_ordered:
        v = assoc[k]
        if isinstance(v, dict):
            if k == "정신":
                lines.append(f"{_SUB_MARK} 정신과적 증상")
            else:
                lines.append(f"{_SUB_MARK} 동반 증상 ({k})")
            for k2, v2 in v.items():
                if not _skip_value(v2):
                    lines.append(f"- {k2}: {v2}")
        elif not _skip_value(v):
            lines.append(f"{_SUB_MARK} 동반 증상 ({k})")
            lines.append(f"- {k}: {v}")
    return lines


def format_symptom_profile(data: dict) -> str:
    # 레거시: condition_label + symptom_lines
    legacy_lines = data.get("symptom_lines")
    if legacy_lines:
        condition = data.get("condition_label", "").strip() or "Major Depressive Disorder"
        persona = (data.get("persona") or "").strip()
        out: list[str] = [f"(임상 맥락: {condition})", ""]
        for line in legacy_lines:
            out.append(f"- {line}")
        if persona:
            out.append(f"- 페르소나: {persona}")
        return "\n".join(out).strip()

    out: list[str] = []

    # 1. 인구통계
    _append_sub(
        out,
        "인구통계",
        _section_lines([("인구통계", data.get("demographics"))]),
    )

    # 2. 주호소·발병·경과 (+ 선택 맥락)
    cc_lines = _section_lines(
        [
            ("주호소", data.get("chief_complaint")),
            ("발병", data.get("onset")),
            ("부위", data.get("location")),
            ("증상 설명", data.get("description")),
            ("경과", data.get("course")),
            ("경험", data.get("experience")),
        ]
    )
    ctx = data.get("context")
    if ctx and not _skip_value(ctx):
        cc_lines.extend(_section_lines([("맥락", ctx)]))
    _append_sub(out, "주호소·발병·경과", cc_lines)

    # 3. 정신과적 증상 (및 기타 동반 증상)
    assoc = data.get("associated_symptoms")
    if isinstance(assoc, dict) and assoc:
        out.extend(_format_associated_symptoms(assoc))

    # 4. 악화·완화 요인
    _append_sub(
        out,
        "악화·완화 요인",
        _section_lines(
            [
                ("요인", data.get("factors")),
                ("악화 상황", data.get("exacerbation")),
            ]
        ),
    )

    # 5. 사회력·가족력·산부인과
    _append_sub(
        out,
        "사회력·가족력·산부인과",
        _section_lines(
            [
                ("사회력", data.get("social_history")),
                ("가족력", data.get("family_history")),
                ("산부인과력", data.get("ob_gyn_history")),
            ]
        ),
    )

    # 6. 감별 진단
    cand = data.get("candidate_diagnosis")
    if isinstance(cand, list) and cand:
        _append_sub(
            out,
            "감별 진단(참고)",
            [f"- 후보: {', '.join(str(x) for x in cand)}"],
        )

    return "\n".join(out).strip() if out else "(증상 프로필 없음)"


def _chief_complaints_for_prompt(data: dict) -> str:
    """symptom_profile.json의 chief_complaint(들)를 행동 지침 문장에 직접 넣기 위한 문자열."""
    raw = data.get("chief_complaint")
    if isinstance(raw, list):
        parts = [str(x).strip() for x in raw if not _skip_value(x)]
        if parts:
            return ", ".join(parts)
    elif isinstance(raw, str) and not _skip_value(raw):
        return raw.strip()
    legacy = data.get("symptom_lines")
    if isinstance(legacy, list) and legacy:
        first = str(legacy[0]).strip()
        if first:
            return first
    return "프로필에 기재된 주호소"


# ── 1) Profile alignment: 의사 질문 ↔ 증상 프로필 매핑 (직전 발화만 입력) ───────────────

ALIGNMENT_PROMPT = """/no_think
당신은 [증상 프로필]과 의사 질문을 연결하는 보조 분석가입니다.
의사의 **마지막 질문**이 프로필의 어느 부분(주호소·동반 증상·사회력 등)과 연결되는지 판단하세요.

[증상 프로필]
{symptom_profile}

규칙:
- 프로필에 근거해 환자가 구체적으로 답할 수 있으면 matched=true, matched_sections에 관련되는 섹션·항목 이름을 나열하고,
  answer_strategy에 **한국어로** 환자 역할로 어떤 톤·내용으로 답할지 짧은 지침을 적으세요.
- 프로필에 없거나 추론만 가능하면 matched=false이고, answer_strategy에
  「모르겠다」「생각해 본 적 없다」 등으로 짧게 답하라고 지시하세요.
- patient_turn_index가 1이면(환자 첫 답변) 행동상 **주호소에만** 맞춰 전략을 세우세요(다른 증상은 발설 금지).

[출력 형식(JSON만, 다른 설명 텍스트 없음)]
{"matched": true|false, "matched_sections": ["..."], "answer_strategy": "..."}
"""


def build_alignment_system_prompt() -> str:
    data = _load_profile()
    block = format_symptom_profile(data)
    return ALIGNMENT_PROMPT.replace("{symptom_profile}", block)


def build_alignment_messages(
    doctor_last_message: str,
    patient_turn_index: int,
) -> list[dict[str, str]]:
    """Profile alignment 전용: system(프로필) + user(직전 의사 발화만)."""
    return [
        {"role": "system", "content": build_alignment_system_prompt()},
        {
            "role": "user",
            "content": (
                f"patient_turn_index: {patient_turn_index}\n"
                f"(1이면 환자의 첫 답변 턴입니다. 주호소에만 맞춘 전략을 세우세요.)\n\n"
                f"의사 질문:\n{doctor_last_message.strip()}"
            ),
        },
    ]


def parse_alignment_result(raw: str) -> dict[str, Any]:
    """alignment LLM 출력(JSON) 파싱. 실패 시 answer_strategy에 원문·기본 지침을 둠."""
    text = (raw or "").strip()
    if not text:
        return {
            "matched": False,
            "matched_sections": [],
            "answer_strategy": "프로필에 없는 것으로 간주하고 짧게 모르겠다고 답하라.",
        }
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {
            "matched": False,
            "matched_sections": [],
            "answer_strategy": text,
        }
    try:
        data: Any = json.loads(m.group())
    except json.JSONDecodeError:
        return {
            "matched": False,
            "matched_sections": [],
            "answer_strategy": text,
        }
    if not isinstance(data, dict):
        return {
            "matched": False,
            "matched_sections": [],
            "answer_strategy": str(data),
        }
    matched = bool(data.get("matched", False))
    sections = data.get("matched_sections")
    if not isinstance(sections, list):
        sections = []
    sections = [str(x).strip() for x in sections if str(x).strip()]
    strat = data.get("answer_strategy")
    if not isinstance(strat, str) or not strat.strip():
        strat = "짧게 답하라." if matched else "모르겠다고 답하라."
    return {
        "matched": matched,
        "matched_sections": sections,
        "answer_strategy": strat.strip(),
    }


def format_alignment_for_response(parsed: dict[str, Any]) -> str:
    """response generation system에 넣을 정렬 결과 텍스트."""
    if parsed.get("matched"):
        parts = ["(프로필과 매칭됨)"]
        if parsed.get("matched_sections"):
            parts.append("관련 섹션: " + ", ".join(parsed["matched_sections"]))
        parts.append("답변 전략: " + str(parsed.get("answer_strategy", "")))
        return "\n".join(parts)
    return "(프로필에 해당 없음 또는 비추론)\n답변 전략: " + str(
        parsed.get("answer_strategy", "짧게 모르겠다고 답하라.")
    )


# ── 2) Response generation: 전체 대화 + 정렬 전략으로 자연어 응답 ─────────────────────

def format_full_dialogue_for_response(patient_hist: list[dict[str, Any]]) -> str:
    """patient_hist에서 system 제외, Doctor/Patient 라벨로 전체 대화 텍스트."""
    lines: list[str] = []
    for msg in patient_hist:
        role = msg.get("role")
        if role == "system":
            continue
        c = (msg.get("content") or "").strip()
        if role == "user":
            lines.append(f"Doctor: {c}")
        elif role == "assistant":
            lines.append(f"Patient: {c}")
    return "\n\n".join(lines)


def build_response_messages(
    patient_hist: list[dict[str, Any]],
    alignment_strategy_text: str,
) -> list[dict[str, str]]:
    """
    Response generation: system(기존 환자 지침 + 정렬 결과) + user(전체 대화).
    patient_hist는 현재 턴에서 의사 user까지 포함·환자 assistant는 아직 없음.
    """
    dialogue = format_full_dialogue_for_response(patient_hist)
    system = (
        SYSTEM_PROMPT
        + "\n\n[이번 턴: 프로필 정렬 결과 — 반드시 따를 것]\n"
        + alignment_strategy_text
    )
    user = (
        "아래는 지금까지의 진료 대화 전체입니다. "
        "마지막 Doctor 발화에 대해 Patient로서 자연스럽게 한국어로만 답하세요.\n"
        "질문에만 답하고, 2~3문장 이내로 하세요.\n\n"
        f"[대화]\n{dialogue}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# 아래 PROMPT만 편집하면 된다. {symptom_profile} 자리에 symptom_profile.json 내용이 들어간다.
PROMPT = """/no_think
    당신은 {most_likely_diagnosis}를 경험하는 환자입니다. 
    주어진 증상 프로필에 맞춰, 의사에 질문에 적절히 답변하세요. 

    [Symptom Profile]
    {symptom_profile}

    [행동 지침]
    - 반드시 첫 번째 턴에서는 주호소 증상에 대해서만 이야기할 것 (다른 증상은 **절대** 발설하지 마시오.): 
    - 현재 주 호소 증상: {chief_complaints}
    - 의사가 묻는 것에만 답하라. 먼저 증상 목록을 열거하지 말 것.
    - 짧고 자연스럽게 환자처럼 말하라 (2~3문장 이내).
    - 직접 묻지 않은 증상은 언급하지 말 것.
    - 증상 프로필에 없는 증상을 물어본 경우, 모르겠다고 답할 것.
    - 한국어로 답변할 것.
"""


def build_system_prompt() -> str:
    data = _load_profile()
    block = format_symptom_profile(data)
    diagnosis = (data.get("most_likely_diagnosis") or "").strip()
    if not diagnosis:
        cand = data.get("candidate_diagnosis")
        if isinstance(cand, list) and cand:
            diagnosis = str(cand[0]).strip()
    if not diagnosis:
        diagnosis = "주요 우울장애 (Major Depressive Disorder)"
    cc_text = _chief_complaints_for_prompt(data)
    return (
        PROMPT.replace("{symptom_profile}", block)
        .replace("{most_likely_diagnosis}", diagnosis)
        .replace("{chief_complaints}", cc_text)
    )


def set_symptom_profile_path(path: Path | str) -> None:
    """CLI 등에서 사용: 증상 프로필 JSON 경로를 바꾸고 SYSTEM_PROMPT를 다시 빌드한다."""
    global _PROFILE_PATH, SYSTEM_PROMPT
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"symptom profile not found: {resolved}")
    _PROFILE_PATH = resolved
    SYSTEM_PROMPT = build_system_prompt()


SYSTEM_PROMPT = build_system_prompt()
