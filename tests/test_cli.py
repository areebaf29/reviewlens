import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.cli import main

DEMO = os.path.join(ROOT, "data", "demo_reviews_synthetic.csv")


def run(capsys, argv):
    code = main(argv)
    out = capsys.readouterr().out
    return code, out


def test_ask_prints_an_answer_and_names_the_generator(capsys):
    code, out = run(capsys, ["--data", DEMO, "--embedder", "lsa", "ask", "battery life", "-k", "2"])
    assert code == 0
    assert out.strip()
    assert "[generator: " in out


def test_ask_reports_the_verbatim_mode_when_no_model_is_used(capsys):
    code, out = run(capsys, ["--data", DEMO, "--embedder", "lsa", "ask", "battery life"])
    assert code == 0
    assert "verbatim quotes, no text generation" in out


def test_ask_abstains_instead_of_printing_a_generator_line_when_nothing_matches(capsys):
    code, out = run(capsys, ["--data", DEMO, "--embedder", "lsa", "ask", "quantum tunnelling in the packaging"])
    assert code == 0
    assert "Not enough evidence" in out
    assert "[generator:" not in out


def test_ask_passes_the_star_filters_through(capsys):
    # A question no 5-star review can answer, asked with --min-stars 5, still has to run.
    code, out = run(capsys, ["--data", DEMO, "--embedder", "lsa", "ask", "battery life", "--min-stars", "5"])
    assert code == 0
    assert out.strip()


def test_topics_lists_one_line_per_topic(capsys):
    code, out = run(capsys, ["--data", DEMO, "--embedder", "lsa", "topics", "-n", "3"])
    assert code == 0
    lines = [l for l in out.splitlines() if l.strip()]
    assert 1 <= len(lines) <= 3
    assert "avg " in lines[0] and "chunks" in lines[0]


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--data", DEMO, "--embedder", "lsa"])
    assert exc.value.code == 2


def test_an_unknown_command_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--data", DEMO, "--embedder", "lsa", "summarise"])
    assert exc.value.code == 2


def test_the_store_choice_is_validated(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--data", DEMO, "--embedder", "lsa", "--store", "faiss", "ask", "battery"])
    assert exc.value.code == 2


def test_a_non_positive_k_is_rejected(capsys):
    # Without the check this asked for zero sources and abstained with exit 0.
    with pytest.raises(SystemExit) as exc:
        main(["--data", DEMO, "--embedder", "lsa", "ask", "battery life", "-k", "0"])
    assert exc.value.code == 2
    assert "-k must be a positive integer" in capsys.readouterr().err


def test_a_star_filter_outside_one_to_five_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--data", DEMO, "--embedder", "lsa", "ask", "battery life", "--min-stars", "9"])
    assert exc.value.code == 2
    assert "--min-stars must be between 1 and 5" in capsys.readouterr().err


def test_an_inverted_star_range_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--data", DEMO, "--embedder", "lsa", "ask", "battery life", "--min-stars", "4", "--max-stars", "2"])
    assert exc.value.code == 2
    assert "--min-stars cannot be greater than --max-stars" in capsys.readouterr().err


def test_a_valid_star_range_still_runs(capsys):
    code, out = run(capsys, ["--data", DEMO, "--embedder", "lsa", "ask", "battery life", "--min-stars", "1", "--max-stars", "5"])
    assert code == 0
    assert out.strip()


def test_a_non_positive_topic_count_is_rejected(capsys):
    # `topics -n 0` printed nothing and exited 0.
    with pytest.raises(SystemExit) as exc:
        main(["--data", DEMO, "--embedder", "lsa", "topics", "-n", "0"])
    assert exc.value.code == 2
    assert "-n must be a positive integer" in capsys.readouterr().err
