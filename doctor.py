from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DOCTOR_MEMORY_FILE = Path(__file__).resolve().parent / "doctor_memory.json"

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
    asked_questions: list[str] | None = None,
    candidates: list[str] | None = None,
) -> str:
    asked_list = list(asked_questions or [])
    cand_list = list(candidates or [])

    if cand_list:
        candidate_block = (
            "\n[추정 후보 질환]\n" + "\n".join(f"- {c}" for c in cand_list)
        )
    else:
        candidate_block = ""

    asked_block = ""
    if asked_list:
        asked_block = "\n[이미 한 질문]\n" + "\n".join(f"- {q}" for q in asked_list)

    return f"""/no_think
    당신은 정신건강의학과 전문의입니다.
    당신의 목표는 환자와의 인터뷰를 통해 환자의 정확한 병명을 알아내는 것입니다.
    
    지금까지의 인터뷰 내용과 감별 후보 진단을 바탕으로, 정확한 병명을 알아내기 위한 후속 질문을 1개 제시하시오. 
    
    [Candidate Diseases]
    {candidate_block}

    [Already Asked Questions]
    {asked_block}

    [Interview Strategy]
    - 주어진 환자와의 대화를 바탕으로, 추정하는 질환 목록을 생각하라.
    - 이후 이 후보 질환 목록을 좁히는 follow-up 질문을 1개 제시하라.
    - 질문은 환자가 이해하기 쉽도록 명료하게 하라. 최대 두 줄까지 할 수 있다.
    - 인터뷰는 최대 약 {max_turns}회 동안 이루어지므로, 이를 고려하여 최적의 전략을 세워라.
    - 반드시 한국어로 대화하라.

    [Output Format]
    반드시 환자에게 할 질문만 텍스트로 반환하세요. 설명이나 추론 과정은 포함하지 마세요.
"""


def get_final_diagnosis_system_prompt() -> str: # final diagnosis system prompt
    return """/no_think
    당신은 정신건강의학과 전문의입니다.
    당신의 목표는 환자와의 인터뷰를 통해 환자의 정확한 병명을 알아내는 것입니다.
    
    전체 인터뷰 내용과 감별 후보 집합을 바탕으로 최종 진단 레포트를 작성하라. 

    [Final Report]
    - Final Diagnosis: (Diagnosis Name and DSM-5/ICD Code)
    - Candidate Diagnoses: (Top 2~3 Candidate Diagnoses)
    - Diagnosis Basis: (Summary of collected core symptoms)
    """


def opening_user_message() -> str: # opening user message
    return (
        "환자가 진료실에 들어왔습니다. "
        "간단히 인사한 후 먼저 어떤 문제로 내원했는지 물어보세요."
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


def new_doctor_memory() -> dict[str, Any]: # initializing doctor memory (json)
    return {
        "schema": "doctor_memory/v1",
        "status": "running",
        "latest_inference": None,
        "inference_history": [],
    }


def update_doctor_memory_after_inference( # updating doctor memory (json)
    state: dict[str, Any],
    *,
    turn: int,
    candidates: list[str],
    note: str | None,
    raw_model: str,
) -> dict[str, Any]:
    preview = (raw_model or "").strip()
    if len(preview) > 1200:
        preview = preview[:1200] + "…"

    entry: dict[str, Any] = {
        "turn": turn,
        "candidates": list(candidates),
        "note": note,
        "raw_preview": preview,
    }
    state["inference_history"].append(entry)
    state["latest_inference"] = entry
    return state


def finalize_doctor_memory( # store doctor memory when interview is finished
    state: dict[str, Any],
    *,
    closed_at_patient_turn: int,
    final_candidates_used: list[str],
) -> dict[str, Any]:
    state["status"] = "completed"
    state["closed_at_patient_turn"] = closed_at_patient_turn
    state["final_candidates_used"] = list(final_candidates_used)
    return state


def persist_doctor_memory_json(state: dict[str, Any]) -> None: # save doctor memory as json file
    try:
        DOCTOR_MEMORY_FILE.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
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
