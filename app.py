import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_ENDPOINT = "https://lumos-ws.services.ai.azure.com/openai/v1/"
DEFAULT_DEPLOYMENT = "Kimi-K2.6"
DEFAULT_PATIENTS_PATH = "patientData.csv"
DEFAULT_SYMPTOMS_PATH = "symptomps.csv"
DEFAULT_DIAGNOSIS_PATH = "diagnosis.csv"

SYMPTOM_FIELDS = [
    "conversation_id", "symptom_name", "location", "onset", "character", "severity",
    "provoking", "relieving", "pattern", "association", "detail", "duration",
    "mechanism", "depth", "pain_score", "source_turn"
]


st.set_page_config(page_title="Clinical Chat", page_icon="💬", layout="centered")


def get_client() -> tuple[OpenAI | None, str | None]:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", DEFAULT_ENDPOINT)
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT", DEFAULT_DEPLOYMENT)
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        return None, "AZURE_OPENAI_API_KEY not found."
    return OpenAI(base_url=endpoint, api_key=api_key), deployment_name


def get_patients_path() -> Path:
    return Path(os.getenv("PATIENT_DATA_PATH", DEFAULT_PATIENTS_PATH))


def get_symptoms_path() -> Path:
    return Path(os.getenv("SYMPTOMS_DATA_PATH", DEFAULT_SYMPTOMS_PATH))


def get_diagnosis_path() -> Path:
    return Path(os.getenv("DIAGNOSIS_DATA_PATH", DEFAULT_DIAGNOSIS_PATH))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path.resolve()}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def clean_row(row: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in row.items() if v not in (None, "")}


def append_csv_row(path: Path, fieldnames: list[str], row: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def build_dataset() -> dict[str, Any]:
    patients = read_csv_rows(get_patients_path())
    symptoms = read_csv_rows(get_symptoms_path())
    diagnoses = read_csv_rows(get_diagnosis_path())

    by_conversation: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "patient": {},
        "symptoms": [],
        "diagnosis": {}
    })

    for row in patients:
        by_conversation[row["conversation_id"]]["patient"] = clean_row(row)

    for row in symptoms:
        by_conversation[row["conversation_id"]]["symptoms"].append(clean_row(row))

    for row in diagnoses:
        by_conversation[row["conversation_id"]]["diagnosis"] = clean_row(row)

    return {
        "conversations": dict(by_conversation),
        "metadata": {
            "patient_file": str(get_patients_path()),
            "symptom_file": str(get_symptoms_path()),
            "diagnosis_file": str(get_diagnosis_path()),
            "conversation_count": len(by_conversation),
        },
    }


def json_text(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def fallback_answer(question: str, data: dict[str, Any]) -> str:
    q = question.lower()
    for conv_id, conv in data["conversations"].items():
        blob = json.dumps(conv, ensure_ascii=False).lower()
        if any(token in blob for token in q.split() if len(token) > 2):
            return (
                f"No API key was configured, so this is a basic local fallback. "
                f"The most relevant conversation looks like '{conv_id}'.\n\n"
                f"```json\n{json.dumps(data['conversations'][conv_id], ensure_ascii=False, indent=2)}\n```"
            )
    return "No API key was configured, and the local fallback could not find a strong match in the CSV-derived data."


def ask_model(question: str, data: dict[str, Any]) -> str:
    client, deployment_name = get_client()
    if client is None:
        return fallback_answer(question, data)

    response = client.chat.completions.create(
        model=deployment_name,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a clinical demo assistant. "
                    "Answer only from the provided structured patient, symptom, and diagnosis data. "
                    "Do not invent facts. "
                    "If the data does not contain the answer, say: 'I can't find that in the local data files.'"
                ),
            },
            {
                "role": "user",
                "content": (
                    "Here is the local structured dataset built from CSV files:\n\n"
                    f"```json\n{json_text(data)}\n```\n\n"
                    f"Question: {question}"
                ),
            },
        ],
    )
    return response.choices[0].message.content or "No response returned."


def refresh_dataset() -> None:
    st.session_state["dataset"] = build_dataset()


st.title("Clinical Chat")
st.caption("Ask questions about the locally stored patient, symptom, and diagnosis data.")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "dataset" not in st.session_state:
    try:
        refresh_dataset()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

with st.expander("Doctor symptom update"):
    conversation_ids = sorted(st.session_state["dataset"]["conversations"].keys())
    with st.form("add_symptom_form", clear_on_submit=True):
        conversation_id = st.selectbox("Conversation", conversation_ids)
        doctor_prompt = st.text_area("Doctor symptom text", placeholder="e.g. patient reports sharp right-sided chest pain with shortness of breath for 2 hours")
        submitted = st.form_submit_button("Add symptom")

        if submitted:
            if not doctor_prompt.strip():
                st.error("Please enter a doctor symptom text.")
            else:
                client, deployment_name = get_client()
                if client is None:
                    st.error("AZURE_OPENAI_API_KEY not found.")
                else:
                    schema = {
                        "conversation_id": conversation_id,
                        "symptom_name": "string",
                        "location": "string",
                        "onset": "string",
                        "character": "string",
                        "severity": "string",
                        "provoking": "string",
                        "relieving": "string",
                        "pattern": "string",
                        "association": "string",
                        "detail": "string",
                        "duration": "string",
                        "mechanism": "string",
                        "depth": "string",
                        "pain_score": "string",
                        "source_turn": "doctor_update"
                    }
                    response = client.chat.completions.create(
                        model=deployment_name,
                        temperature=0,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": "Extract a single symptom row from the doctor text. Return only valid JSON with all fields filled as strings. If a field is missing, infer the best concise value from the text and context. Always include the conversation_id provided by the user."},
                            {"role": "user", "content": f"""Conversation context: {conversation_id}
Required JSON keys: {json.dumps(schema, ensure_ascii=False)}
Doctor text: {doctor_prompt}"""}
                        ],
                    )
                    raw = response.choices[0].message.content or "{}"
                    try:
                        parsed = json.loads(raw)
                    except Exception:
                        parsed = schema | {"symptom_name": doctor_prompt.strip(), "detail": doctor_prompt.strip()}
                    parsed["conversation_id"] = conversation_id
                    parsed["source_turn"] = "doctor_update"
                    for k in SYMPTOM_FIELDS:
                        parsed[k] = str(parsed.get(k, "")).strip()
                    if not parsed["symptom_name"]:
                        parsed["symptom_name"] = doctor_prompt.strip()
                    if not parsed["detail"]:
                        parsed["detail"] = doctor_prompt.strip()
                    append_csv_row(get_symptoms_path(), SYMPTOM_FIELDS, parsed)
                    refresh_dataset()
                    st.success(f"Added symptom '{parsed['symptom_name']}' to {get_symptoms_path().name} for {conversation_id}.")

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask about a patient, symptom, diagnosis, or conversation")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask_model(prompt, st.session_state["dataset"])
            st.markdown(answer)