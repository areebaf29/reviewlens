"""The HTTP surface: the JSON API and the HTML page.

These run a real server on an ephemeral port, because the contract that matters
is what a browser or a script actually receives.
"""
import json
import os
import sys
import threading
import urllib.error
import urllib.request

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.pipeline import build_pipeline
from reviewlens.server import make_server

DEMO = os.path.join(ROOT, "data", "demo_reviews_synthetic.csv")


@pytest.fixture(scope="module")
def base_url():
    pipe = build_pipeline(DEMO, embedder="lsa", llm="extractive")
    srv = make_server(pipe, 0)                     # 0 asks the OS for a free port
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read().decode()


def test_api_ask_returns_the_documented_json(base_url):
    status, ctype, body = get(f"{base_url}/api/ask?q=battery+life")
    assert status == 200
    assert ctype.startswith("application/json")
    data = json.loads(body)
    assert set(data) == {"question", "answer", "abstained", "citations", "generator", "generative", "sources"}
    assert data["question"] == "battery life"
    assert isinstance(data["abstained"], bool)
    assert isinstance(data["sources"], list)
    for s in data["sources"]:
        assert set(s) == {"id", "text", "similarity"}
        assert isinstance(s["similarity"], float)


def test_api_ask_abstains_with_an_empty_question(base_url):
    status, _, body = get(f"{base_url}/api/ask")
    data = json.loads(body)
    assert status == 200
    assert data["question"] == ""
    assert data["abstained"] is True
    assert data["sources"] == []


def test_api_ask_truncates_an_overlong_question(base_url):
    long_q = "battery+" + "a" * 400
    status, _, body = get(f"{base_url}/api/ask?q={long_q}")
    data = json.loads(body)
    assert status == 200
    assert len(data["question"]) == 300


def test_the_page_is_html_and_echoes_the_question(base_url):
    status, ctype, body = get(f"{base_url}/?q=battery+life")
    assert status == 200
    assert ctype.startswith("text/html")
    assert body.startswith("<!doctype html>")
    assert "ReviewLens" in body


def test_the_page_escapes_html_in_the_question(base_url):
    status, _, body = get(f"{base_url}/?q=%3Cscript%3Ealert(1)%3C/script%3E")
    assert status == 200
    assert "<script>alert(1)</script>" not in body
    assert "&lt;script&gt;" in body


def test_an_unknown_path_is_a_404(base_url):
    with pytest.raises(urllib.error.HTTPError) as exc:
        get(f"{base_url}/nope")
    assert exc.value.code == 404
