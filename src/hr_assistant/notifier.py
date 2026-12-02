"""Envoi des actions RH vers un workflow n8n (webhook)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class N8nNotifier:
    def __init__(
        self, webhook_url: str | None, timeout: float = 5.0, client: httpx.Client | None = None
    ) -> None:
        self.webhook_url = webhook_url
        self.timeout = timeout
        self.client = client
        self.sent: list[dict[str, Any]] = []  # historique local (utile pour la démo et les tests)

    def notify(self, event: str, payload: dict[str, Any]) -> str:
        """Publie un événement ; renvoie "envoyée", "non_configurée" ou "échec"."""
        body = {"event": event, "sent_at": datetime.now(UTC).isoformat(), "data": payload}
        self.sent.append(body)
        if not self.webhook_url:
            return "non_configurée"
        try:
            client = self.client or httpx.Client(timeout=self.timeout)
            resp = client.post(self.webhook_url, json=body)
            resp.raise_for_status()
            return "envoyée"
        except httpx.HTTPError as exc:  # l'action reste enregistrée dans le SIRH
            logger.warning("Notification n8n en échec (%s) : %s", event, exc)
            return "échec"
