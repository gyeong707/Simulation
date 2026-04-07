import json

from flask import Flask, Response, jsonify, render_template
from flask import stream_with_context

import doctor
import patient
from prompt_display import system_prompt_to_html

from config import CONFIG
from llm import chat as llm_chat
from llm import get_display_model_name
from llm import get_status

app = Flask(__name__)

MAX_TURNS = CONFIG["simulation"]["max_turns"]
_GEN = CONFIG["generation"]
_SERVER = CONFIG["server"]


def _should_log_llm_messages() -> bool:  # log message 출력 설정
    return bool((CONFIG.get("debug") or {}).get("log_llm_messages", False))


def _log_llm_history(which: str, step: str, messages: list) -> None: # terminal에 log message 출력
    if not _should_log_llm_messages():
        return
    print(
        f"\n========== {which} | {step} | {len(messages)} messages ==========",
        flush=True,
    )
    print(json.dumps(messages, ensure_ascii=False, indent=2), flush=True)


@app.route("/")
def index(): # prompt 불러와서 html 화면에 출력 
    return render_template(
        "index.html",
        patient_system_html=system_prompt_to_html(patient.SYSTEM_PROMPT),
        doctor_inference_html=system_prompt_to_html(doctor.get_inference_system_prompt()),
        doctor_questioning_html=system_prompt_to_html(
            doctor.get_questioning_system_prompt(MAX_TURNS, [], [])
        ),
        doctor_final_html=system_prompt_to_html(doctor.get_final_diagnosis_system_prompt()),
        model_name=get_display_model_name(),
        max_turns=MAX_TURNS,
    )


@app.route("/api/status") # model loading 완료 여부 출력 
def status():
    return jsonify(get_status())


@app.route("/simulate") # start simulation
def simulate(): # prompts loading
    patient_system = patient.SYSTEM_PROMPT 
    inference_system = doctor.get_inference_system_prompt()
    final_system = doctor.get_final_diagnosis_system_prompt()
    diag_tokens = int(_GEN["diagnosis_max_new_tokens"])
    inf_tokens = int(_GEN.get("inference_max_new_tokens", 400))

    @stream_with_context
    def _gen(): # run simulation
        doctor_memory: dict = doctor.new_doctor_memory() # initializing doctor memory
        patient_hist: list[dict] = [{"role": "system", "content": patient_system}] # initializing patient history
        questioning_hist: list[dict] = [ # initializing questioning history
            {
                "role": "system",
                "content": doctor.get_questioning_system_prompt(MAX_TURNS, [], []), # max_turns, asked_questions, candidates
            }
        ]
        transcript: list[tuple[str, str]] = []

        def emit(obj: dict) -> str:
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

        yield emit({"event": "start"})
        yield emit({"event": "doctor_memory", "state": doctor_memory})

        try:
            # ── Opening (questioning phase only) ──────────────────────────
            questioning_hist.append({"role": "user", "content": doctor.opening_user_message()})
            _log_llm_history("Doctor LLM (questioning)", "opening", questioning_hist)
            doctor_msg = llm_chat(questioning_hist)
            questioning_hist.append({"role": "assistant", "content": doctor_msg})
            transcript.append(("doctor", doctor_msg))

            yield emit({"event": "turn", "turn": 0, "role": "doctor", "content": doctor_msg})
            yield emit(
                {
                    "event": "question_log",
                    "turn": 0,
                    "phase": "questioning",
                    "content": doctor_msg,
                }
            )

            patient_hist.append({"role": "user", "content": doctor_msg})

            for t in range(1, MAX_TURNS + 1):
                _log_llm_history("Patient LLM", f"turn {t}", patient_hist)
                patient_msg = llm_chat(patient_hist)
                patient_hist.append({"role": "assistant", "content": patient_msg})
                transcript.append(("patient", patient_msg))

                yield emit({"event": "turn", "turn": t, "role": "patient", "content": patient_msg})

                tr_text = doctor.format_interview_transcript(transcript)

                # ── Inference phase ─────────────────────────────────────
                inf_messages = [
                    {"role": "system", "content": inference_system},
                    {"role": "user", "content": doctor.inference_user_payload(tr_text)},
                ]
                _log_llm_history("Doctor LLM (inference)", f"turn {t}", inf_messages)
                inf_raw = llm_chat(inf_messages, max_new_tokens=inf_tokens)
                candidates, inf_note = doctor.parse_inference_result(inf_raw)
                doctor.update_doctor_memory_after_inference(
                    doctor_memory,
                    turn=t,
                    candidates=candidates,
                    note=inf_note,
                    raw_model=inf_raw,
                )
                doctor.persist_doctor_memory_json(doctor_memory)
                yield emit({"event": "doctor_memory", "state": doctor_memory})

                yield emit(
                    {
                        "event": "inference",
                        "turn": t,
                        "candidates": candidates,
                        "note": inf_note,
                        "raw": inf_raw,
                    }
                )

                if doctor.should_finish_interview(candidates, t, MAX_TURNS):
                    fin_messages = [
                        {"role": "system", "content": final_system},
                        {
                            "role": "user",
                            "content": doctor.final_diagnosis_user_payload(
                                tr_text, candidates
                            ),
                        },
                    ]
                    _log_llm_history("Doctor LLM (final)", f"turn {t}", fin_messages)
                    diagnosis = llm_chat(fin_messages, max_new_tokens=diag_tokens)
                    yield emit(
                        {
                            "event": "diagnosis",
                            "turn": t,
                            "role": "doctor",
                            "content": diagnosis,
                        }
                    )
                    doctor.finalize_doctor_memory(
                        doctor_memory,
                        closed_at_patient_turn=t,
                        final_candidates_used=candidates,
                    )
                    doctor.persist_doctor_memory_json(doctor_memory)
                    yield emit({"event": "doctor_memory", "state": doctor_memory})
                    break

                # ── Questioning phase (follow-up) ────────────────────────
                asked_questions = [q for role, q in transcript if role == "doctor"]
                questioning_hist[0] = {
                    "role": "system",
                    "content": doctor.get_questioning_system_prompt(
                        MAX_TURNS, asked_questions, candidates
                    ),
                }
                questioning_hist.append(
                    {
                        "role": "user",
                        "content": doctor.questioning_followup_user_payload(
                            patient_msg, tr_text, candidates
                        ),
                    }
                )
                _log_llm_history(
                    "Doctor LLM (questioning)",
                    f"follow-up after turn {t}",
                    questioning_hist,
                )
                doctor_msg = llm_chat(questioning_hist)
                questioning_hist.append({"role": "assistant", "content": doctor_msg})
                transcript.append(("doctor", doctor_msg))

                yield emit({"event": "turn", "turn": t, "role": "doctor", "content": doctor_msg})
                yield emit(
                    {
                        "event": "question_log",
                        "turn": t,
                        "phase": "questioning",
                        "content": doctor_msg,
                    }
                )

                patient_hist.append({"role": "user", "content": doctor_msg})

        except Exception as e:
            doctor_memory["status"] = "error"
            doctor_memory["error"] = str(e)
            doctor.persist_doctor_memory_json(doctor_memory)
            yield emit({"event": "doctor_memory", "state": doctor_memory})
            yield emit({"event": "error", "message": str(e)})

        yield emit({"event": "done"})

    return Response(
        _gen(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


if __name__ == "__main__":
    app.run(
        host=str(_SERVER["host"]),
        port=int(_SERVER["port"]),
        debug=bool(_SERVER.get("debug", False)),
        threaded=bool(_SERVER.get("threaded", True)),
    )
