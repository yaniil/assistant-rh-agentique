from fakes import ScriptedChatModel, tool_call
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from hr_assistant.api import create_app


def test_chat_endpoint(make_assistant):
    llm = ScriptedChatModel(
        responses=[
            tool_call("search_hr_documents", query="mariage"),
            AIMessage("Vous avez droit à 4 jours pour votre mariage [conges#5]."),
        ]
    )
    client = TestClient(create_app(make_assistant(llm)))
    resp = client.post("/chat", json={"employee_id": "E001", "message": "Congé mariage ?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sources"][0]["id"] == "conges#5"
    assert body["verified"] is True


def test_unknown_employee_404(make_assistant):
    client = TestClient(create_app(make_assistant(ScriptedChatModel(responses=[]))))
    assert client.post("/chat", json={"employee_id": "X", "message": "hi"}).status_code == 404
    assert client.get("/employees/X/requests").status_code == 404


def test_health_and_ingest(make_assistant):
    client = TestClient(create_app(make_assistant(ScriptedChatModel(responses=[]))))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/ingest").json()["chunks_indexed"] == 25
