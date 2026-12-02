import httpx

from hr_assistant.notifier import N8nNotifier


def test_not_configured():
    notifier = N8nNotifier(None)
    assert notifier.notify("x", {"a": 1}) == "non_configurée"
    assert notifier.sent[0]["event"] == "x"


def test_posts_to_webhook():
    received = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    notifier = N8nNotifier("http://n8n/webhook/hr-actions", client=client)
    assert notifier.notify("hr_ticket.created", {"id": "TK-0001"}) == "envoyée"
    assert received[0].url == "http://n8n/webhook/hr-actions"
    assert b"hr_ticket.created" in received[0].content


def test_failure_is_reported_not_raised():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    assert N8nNotifier("http://n8n/x", client=client).notify("e", {}) == "échec"
