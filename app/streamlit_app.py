"""Interface de chat Streamlit (appelle l'API FastAPI)."""

from __future__ import annotations

import os
import uuid

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
EMPLOYEES = {"E001": "Camille Martin", "E002": "Karim Benali", "E003": "Léa Dubois"}

st.set_page_config(page_title="Assistant RH", page_icon="💼")
st.title("💼 Assistant RH")

with st.sidebar:
    employee = st.selectbox(
        "Salarié connecté", list(EMPLOYEES), format_func=lambda e: f"{EMPLOYEES[e]} ({e})"
    )
    if st.button("Nouvelle conversation") or st.session_state.get("employee") != employee:
        st.session_state.update(employee=employee, thread=uuid.uuid4().hex, history=[])
    st.caption(
        "Exemples : « Combien de jours de télétravail ? », « Quel est mon solde ? », "
        "« Pose-moi des CP du 21 au 24 décembre »."
    )


def render(turn: dict) -> None:
    st.markdown(turn["answer"])
    for src in turn.get("sources", []):
        st.caption(f"📄 [{src['id']}] {src['title']}")
    for action in turn.get("actions", []):
        st.success(
            f"✔ {action['type']} {action['id']} — notification n8n : {action['notification']}"
        )


for role, content in st.session_state.history:
    with st.chat_message(role):
        render(content) if role == "assistant" else st.markdown(content)

if question := st.chat_input("Posez votre question RH…"):
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Recherche en cours…"):
        try:
            resp = httpx.post(
                f"{API_URL}/chat",
                timeout=120,
                json={
                    "employee_id": employee,
                    "message": question,
                    "thread_id": st.session_state.thread,
                },
            )
            resp.raise_for_status()
            turn = resp.json()
        except httpx.HTTPError as exc:
            turn = {"answer": f"Erreur de l'API : {exc}"}
        render(turn)
    st.session_state.history.append(("assistant", turn))
