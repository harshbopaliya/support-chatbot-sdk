import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_DB", str(tmp_path / "chats.db"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import importlib

    import examples.app as app_module

    importlib.reload(app_module)
    return TestClient(app_module.app)


def sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_sse_chat_with_tool_and_ownership(client):
    r = client.post("/chat", json={"message": "where is order 1042?"}, headers={"x-user-id": "u_demo"})
    events = sse(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "conversation" and "tool_call" in kinds and kinds[-1] == "done"
    done = events[-1][1]
    assert "shipped" in done["text"]
    cid = events[0][1]["id"]
    # someone else's order: the tool scopes by the authenticated user
    r2 = sse(client.post("/chat", json={"message": "order 1043", "conversation_id": cid}).text)
    assert any(e == "tool_result" and not d["ok"] for e, d in r2)
    # another user can't read the conversation
    assert client.get(f"/conversations/{cid}", headers={"x-user-id": "u_other"}).status_code == 404
    hist = client.get(f"/conversations/{cid}").json()
    assert hist["messages"][0]["text"] == "where is order 1042?"
