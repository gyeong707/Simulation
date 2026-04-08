from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from utils.paths import DEFAULT_DOCTOR_MEMORY_PATH, DEFAULT_TRANSCRIPT_PATH

DOCTOR_MEMORY_FILE = DEFAULT_DOCTOR_MEMORY_PATH
TRANSCRIPT_FILE = DEFAULT_TRANSCRIPT_PATH

def get_inference_system_prompt() -> str: # inference system prompt
    return """/no_think
    당신은 정신건강의학과 전문의입니다.
    당신의 목표는 환자와의 인터뷰를 통해 환자의 정확한 병명을 알아내는 것입니다.

    지금까지의 인터뷰 대화를 바탕으로 DSM-5 기준 감별 후보 질환을 추론하세요.

    Output Format (JSON only, no other text):
    {"candidates": ["질환명1", "질환명2"], "note": "한 줄 요약"}

    후보가 하나로 좁혀지면 candidates는 원소 1개만 제시하세요.
    정보가 부족하면 후보를 둘 이상 제시하세요.
    """


def get_questioning_system_prompt( # questioning system prompt
    max_turns: int,
    candidates: list[str] | None = None,
) -> str:
    cand_list = list(candidates or [])

    if cand_list:
        candidate_block = (
            "\n[추정 후보 질환]\n" + "\n".join(f"- {c}" for c in cand_list)
        )
    else:
        candidate_block = ""

    return f"""/no_think
    당신은 정신건강의학과 전문의입니다.
    당신의 목표는 환자와의 인터뷰를 통해 환자의 정확한 병명을 알아내는 것입니다.

    지금까지의 인터뷰 내용과 감별 후보 진단을 바탕으로, 정확한 병명을 알아내기 위한 후속 질문을 1개 설계하시오.

    [Candidate Diseases]
    {candidate_block}

    [Interview Strategy]
    - 추정 질환을 좁히는 데 필요한 정보를 한 가지 질문으로 묻는다.
    - 질문 본문(question)은 환자가 이해하기 쉽도록 명료하게, 최대 두 줄까지 한국어로.
    - 인터뷰는 최대 약 {max_turns}회 동안 이루어지므로 전략을 고려한다.

    [Output Format — JSON only, no other text]
    {{
      "category": "질문이 다루는 유형 (예: 증상 유무, 기간, 강도, 악화·완화 요인, 병력, 사회력, 감별 포인트 등)",
      "subcategory": "증상·영역을 묻는 경우에만 구체 항목 (예: 수면, 흥미저하, 식욕, 죄책감). 해당 없으면 null",
      "question": "환자에게 실제로 말할 질문 문장만 (이 필드만 환자에게 전달됨)"
    }}
"""


def get_final_diagnosis_system_prompt() -> str: # final diagnosis system prompt
    return """/no_think
    당신은 정신건강의학과 전문의입니다.
    당신의 목표는 환자와의 인터뷰를 통해 환자의 정확한 병명을 알아내는 것입니다.

    전체 인터뷰 내용과 감별 후보 집합을 바탕으로 최종 진단을 정리하라.

    Output Format (JSON only, no other text):
    {"diagnosis": "최종 진단명 (DSM-5/ICD 코드 포함 가능)", "candidates": ["감별 후보1", "감별 후보2"], "reason": "수집된 핵심 증상에 근거한 한국어 요약"}

    diagnosis: 확정에 가장 가깝다고 보는 단일 진단명(및 코드).
    candidates: 최종까지 고려한 상위 감별 후보 2~3개.
    reason: 진단 근거를 짧게.
    """


def opening_user_message() -> str:  # opening user message
    return (
        "환자가 진료실에 들어왔습니다. "
        "간단히 인사한 후 먼저 어떤 문제로 내원했는지 물어보세요. "
        "위 [Output Format] JSON 규칙을 반드시 지키세요."
    )


def format_interview_transcript(entries: list[tuple[str, str]]) -> str: # conversation transcript formatting
    lines: list[str] = []
    for role, text in entries:
        label = "Doctor" if role == "doctor" else "Patient"
        lines.append(f"{label}: {text.strip()}")
    return "\n\n".join(lines)


def inference_user_payload(transcript: str) -> str: # constructing scripts for inference phase
    return f"Interview Transcript:\n\n{transcript}"


def final_diagnosis_user_payload(transcript: str, candidates: list[str]) -> str: # constructing scripts for final diagnosis
    cand_json = json.dumps(candidates, ensure_ascii=False)
    return (
        f"Candidate Diseases: \n{cand_json}\n\n"
        f"Interview Transcript: \n{transcript}"
    )


def questioning_followup_user_payload( # constructing scripts for questioning phase
    patient_last_message: str,
    transcript: str,
    candidates: list[str],
) -> str:
    cand_json = json.dumps(candidates, ensure_ascii=False)
    return (
        f"Candidate Diseases: \n{cand_json}\n\n"
        f"Interview Transcript: \n{transcript}\n\n"
        f"Patient: {patient_last_message.strip()}"
    )


def parse_inference_result(raw: str) -> tuple[list[str], str | None]:
    text = (raw or "").strip()
    if not text:
        return [], None
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return [], None
    try:
        data: Any = json.loads(m.group())
    except json.JSONDecodeError:
        return [], None

    out: list[str] = []
    note: str | None = None
    if isinstance(data, dict):
        c = data.get("candidates")
        if isinstance(c, list):
            for x in c:
                s = str(x).strip()
                if s:
                    out.append(s)
        n = data.get("note")
        if isinstance(n, str) and n.strip():
            note = n.strip()

    return out, note


def parse_final_diagnosis_result(raw: str) -> dict[str, Any]:
    """최종 진단 LLM 출력(JSON) → diagnosis / candidates / reason."""
    text = (raw or "").strip()
    if not text:
        return {"diagnosis": "", "candidates": [], "reason": ""}
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {"diagnosis": text, "candidates": [], "reason": ""}
    try:
        data: Any = json.loads(m.group())
    except json.JSONDecodeError:
        return {"diagnosis": text, "candidates": [], "reason": ""}
    if not isinstance(data, dict):
        return {"diagnosis": str(data), "candidates": [], "reason": ""}
    diagnosis = str(data.get("diagnosis") or "").strip()
    cand = data.get("candidates")
    candidates: list[str] = []
    if isinstance(cand, list):
        candidates = [str(x).strip() for x in cand if str(x).strip()]
    reason = str(
        data.get("reason")
        or data.get("diagnosis_basis")
        or data.get("basis")
        or ""
    ).strip()
    if not diagnosis:
        diagnosis = text
    return {"diagnosis": diagnosis, "candidates": candidates, "reason": reason}


def parse_questioning_result(raw: str) -> dict[str, Any]:
    """질문 phase LLM 출력(JSON) → category, subcategory, question(환자용)."""
    text = (raw or "").strip()
    if not text:
        return {"category": "", "subcategory": None, "question": ""}
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {"category": "", "subcategory": None, "question": text}
    try:
        data: Any = json.loads(m.group())
    except json.JSONDecodeError:
        return {"category": "", "subcategory": None, "question": text}
    if not isinstance(data, dict):
        return {"category": "", "subcategory": None, "question": text}
    q = str(data.get("question") or "").strip()
    cat = str(data.get("category") or data.get("type") or "").strip()
    sub = data.get("subcategory")
    if sub is None or (isinstance(sub, str) and not sub.strip()):
        sub_norm: str | None = None
    else:
        sub_norm = str(sub).strip()
    if not q:
        q = text
    return {"category": cat, "subcategory": sub_norm, "question": q}


def new_doctor_memory() -> dict[str, Any]: # initializing doctor memory (json)
    return {
        "schema": "doctor_memory/v3",
        "status": "running",
        "final_diagnosis": None,
        "opening_question": None,
        "history": [],
    }


def append_history_entry(
    state: dict[str, Any],
    *,
    turn: int,
    candidates: list[str],
    note: str | None,
    next_question: dict[str, Any] | None,
) -> dict[str, Any]:
    """inference 직후 다음 질문. next_question은 category/subcategory/question 또는 종료 시 null."""
    state["history"].append(
        {
            "turn": turn,
            "candidates": list(candidates),
            "note": note,
            "next_question": next_question,
        }
    )
    return state


def finalize_doctor_memory(
    state: dict[str, Any],
    *,
    closed_at_patient_turn: int,
    final_diagnosis: dict[str, Any],
) -> dict[str, Any]:
    state["status"] = "completed"
    state["closed_at_patient_turn"] = closed_at_patient_turn
    state["final_diagnosis"] = {
        "diagnosis": str(final_diagnosis.get("diagnosis") or ""),
        "candidates": list(final_diagnosis.get("candidates") or []),
        "reason": str(final_diagnosis.get("reason") or ""),
    }
    return state


def persist_doctor_memory_json(
    state: dict[str, Any],
    *,
    path: Path | None = None,
) -> None:
    p = path or DOCTOR_MEMORY_FILE
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def build_interview_transcript_payload(
    entries: list[tuple[str, str]],
    *,
    max_turns_config: int,
    closed_at_patient_turn: int,
    patient_model: str,
    doctor_model: str,
) -> dict[str, Any]:
    """인터뷰 종료 시 저장용: 메타데이터 + turn_id별 doctor/patient 발화."""
    turns: list[dict[str, Any]] = []
    for i, (role, text) in enumerate(entries):
        turns.append(
            {
                "turn_id": i,
                "role": role,
                "content": (text or "").strip(),
            }
        )
    return {
        "metadata": {
            "schema": "interview_transcript/v1",
            "simulation_max_turns": max_turns_config,
            "closed_at_patient_turn": closed_at_patient_turn,
            "patient_model": patient_model,
            "doctor_model": doctor_model,
        },
        "turns": turns,
    }


def persist_interview_transcript_json(
    payload: dict[str, Any],
    *,
    path: Path | None = None,
) -> None:
    p = path or TRANSCRIPT_FILE
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def should_finish_interview(
    candidates: list[str],
    patient_turn_index: int,
    max_turns: int,
) -> bool:
    if patient_turn_index >= max_turns:
        return True
    if len(candidates) == 1:
        return True
    return False
