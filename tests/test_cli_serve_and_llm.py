"""The serve command and the generator dispatch.

serve is the documented way to open the UI, and it is the one CLI path that
does not print an answer, so it gets its own test: the port has to reach the
server and the command has to return cleanly. The generator dispatch is
checked for its refusal, since a typo in REVIEWLENS_LLM should say so rather
than fall back to a different model.
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reviewlens import server as server_module  # noqa: E402
from reviewlens.cli import main  # noqa: E402
from reviewlens.generate import get_llm  # noqa: E402

DEMO = os.path.join(ROOT, "data", "demo_reviews_synthetic.csv")


def test_serve_passes_the_pipe_and_the_port(monkeypatch):
    seen = {}

    def fake_serve(pipe, port):
        seen["pipe"] = pipe
        seen["port"] = port

    monkeypatch.setattr(server_module, "serve", fake_serve)
    code = main(["--data", DEMO, "--embedder", "lsa", "serve", "--port", "8123"])
    assert code == 0
    assert seen["port"] == 8123
    assert seen["pipe"] is not None


def test_an_unknown_generator_name_is_refused(monkeypatch):
    monkeypatch.delenv("REVIEWLENS_LLM", raising=False)
    with pytest.raises(ValueError, match="gpt-9"):
        get_llm("gpt-9")


def test_the_generator_defaults_to_extractive(monkeypatch):
    monkeypatch.delenv("REVIEWLENS_LLM", raising=False)
    llm = get_llm(None)
    assert llm.name.startswith("extractive")
    assert llm.generative is False


def test_the_generator_reads_the_environment(monkeypatch):
    monkeypatch.setenv("REVIEWLENS_LLM", "extractive")
    assert get_llm(None).name.startswith("extractive")
