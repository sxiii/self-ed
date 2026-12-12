"""Notifications: optional ntfy push so the human can review daily/weekly
without watching logs."""
from __future__ import annotations

import logging

import requests

log = logging.getLogger(__name__)


def notify(cfg: dict, title: str, message: str):
    topic = cfg.get("notify", {}).get("ntfy_topic", "")
    if not topic:
        log.info("[notify] %s: %s", title, message)
        return
    try:
        requests.post(f"https://ntfy.sh/{topic}", data=message.encode(),
                      headers={"Title": title, "Priority": "default"},
                      timeout=10)
    except requests.RequestException as e:
        log.warning("notify failed: %s", e)