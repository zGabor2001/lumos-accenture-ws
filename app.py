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


st.set_page_config(page_title="Clinical Chat Demo", page_icon="💬", layout="centered")


def get_client() -> tuple[OpenAI | None, str | None]:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", DEFAULT_ENDPOINT)
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT", DEFAULT_DEPLOYMENT)
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        return None, "AZURE_OPENAI_API_KEY not found."
    return OpenAI(base_url=endpoint, api_key=api_key), deployment_name



def read_csv_rows(path_str: str) -> list[dict[str, str]]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path.resolve()}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))



def clean_row(row: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in row.items() if v not in (None, "")}



def build_dataset() -> dict[str, Any]:
    patients = read_csv_rows(os.getenv("PATIENT_DATA_PATH", DEFAULT_PATIENTS_PATH))
    symptoms = read_csv_rows(os.getenv("SYMPTOMS_DATA_PATH", DEFAULT_SYMPTOMS_PATH))
    diagnoses = read_csv_rows(os.getenv("DIAGNOSIS_DATA_PATH", DEFAULT_DIAGNOSIS_PATH))

    by_conversation: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "patient": {},
        "symptoms": [],
        "diagnosis": {}
    })

    for row in patients:
        conv_id = row["conversation_id"]
        by_conversation[conv_id]["patient"] = clean_row(row)

    for row in symptoms:
        conv_id = row["conversation_id"]
        by_conversation[conv_id]["symptoms"].append(clean_row(row))

    for row in diagnoses:
        conv_id = row["conversation_id"]
        by_conversation[conv_id]["diagnosis"] = clean_row(row)

    return {
        "conversations": by_conversation,
        "metadata": {
            "patient_file": os.getenv("PATIENT_DATA_PATH", DEFAULT_PATIENTS_PATH),
            "symptom_file": os.getenv("SYMPTOMS_DATA_PATH", DEFAULT_SYMPTOMS_PATH),
            "diagnosis_file": os.getenv("DIAGNOSIS_DATA_PATH", DEFAULT_DIAGNOSIS_PATH),
            "conversation_count": len(by_conversation),
        },
    }



def json_text(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)



def fallback_answer(question: str, data: dict[str, Any]) -> str:
    q = question.lower()
    hits = []
    for conv_id, conv in data["conversations"].items():
        blob = json.dumps(conv, ensure_ascii=False).lower()
        if any(token in blob for token in q.split() if len(token) > 2):
            hits.append(conv_id)

    if hits:
        conv_id = hits[0]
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


st.title("Clinical Chat")
st.caption("Ask questions about the locally stored patient, symptom, and diagnosis data.")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "dataset" not in st.session_state:
    try:
        st.session_state["dataset"] = build_dataset()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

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

    st.session_state["messages"].append({"role": "assistant", "content": answer})
