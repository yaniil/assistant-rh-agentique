"""API FastAPI de l'assistant RH.

En production, `employee_id` viendrait du jeton d'authentification (SSO) et non du corps de la
requête ; il est passé explicitement ici pour la démonstration.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hr_assistant.config import get_settings
from hr_assistant.hris import HRISError
from hr_assistant.service import HRAssistant


class ChatRequest(BaseModel):
    employee_id: str = Field(examples=["E001"])
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str = "default"


class Source(BaseModel):
    id: str
    title: str
    source: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    actions: list[dict]
    blocked: bool
    verified: bool


def create_app(assistant: HRAssistant | None = None) -> FastAPI:
    app = FastAPI(title="Assistant RH agentique", version="0.1.0")
    state: dict[str, HRAssistant] = {}

    def get_assistant() -> HRAssistant:
        if "assistant" not in state:
            state["assistant"] = assistant or HRAssistant(get_settings())
        return state["assistant"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> dict:
        try:
            return get_assistant().ask(req.employee_id, req.message, req.thread_id)
        except HRISError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/ingest")
    def ingest() -> dict:
        return {"chunks_indexed": get_assistant().ingest()}

    @app.get("/employees/{employee_id}/requests")
    def employee_requests(employee_id: str) -> dict:
        hris = get_assistant().hris
        try:
            hris.get_employee(employee_id)
        except HRISError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "leave_requests": [r for r in hris.leave_requests if r.employee_id == employee_id],
            "tickets": [t for t in hris.tickets if t.employee_id == employee_id],
        }

    return app


app = create_app()
