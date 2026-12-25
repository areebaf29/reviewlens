"""What a user sees when the chat endpoint is wrong, down or answers with something else."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.generate import OpenAICompatLLM
from reviewlens.ingest import Chunk

CHUNKS = [Chunk("a#0", "a", "battery dies quickly", rating=1)]


def serve(handler_body, status=200):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            handler_body(self)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_a_good_response_is_returned():
    def body(h):
        h.wfile.write(json.dumps({"choices": [{"message": {"content": "  Fine.  "}}]}).encode())
    srv, base = serve(body)
    try:
        assert OpenAICompatLLM(base_url=base).generate("battery?", CHUNKS) == "Fine."
    finally:
        srv.shutdown()


def test_an_http_error_reports_the_status_and_the_server_message():
    def body(h):
        h.wfile.write(b'{"error": "model not found"}')
    srv, base = serve(body, status=404)
    try:
        with pytest.raises(RuntimeError) as exc:
            OpenAICompatLLM(base_url=base).generate("battery?", CHUNKS)
        assert "HTTP 404" in str(exc.value)
        assert "model not found" in str(exc.value)
    finally:
        srv.shutdown()


def test_a_body_without_choices_says_it_is_not_a_completion():
    def body(h):
        h.wfile.write(json.dumps({"unexpected": True}).encode())
    srv, base = serve(body)
    try:
        with pytest.raises(RuntimeError) as exc:
            OpenAICompatLLM(base_url=base).generate("battery?", CHUNKS)
        assert "did not return an OpenAI-compatible completion" in str(exc.value)
    finally:
        srv.shutdown()


def test_a_non_json_body_says_so():
    def body(h):
        h.wfile.write(b"<html>hello</html>")
    srv, base = serve(body)
    try:
        with pytest.raises(RuntimeError) as exc:
            OpenAICompatLLM(base_url=base).generate("battery?", CHUNKS)
        assert "did not return JSON" in str(exc.value)
    finally:
        srv.shutdown()


def test_an_unreachable_endpoint_says_it_cannot_reach_it():
    llm = OpenAICompatLLM(base_url="http://127.0.0.1:9/v1")
    with pytest.raises(RuntimeError) as exc:
        llm.generate("battery?", CHUNKS)
    assert "cannot reach" in str(exc.value)
