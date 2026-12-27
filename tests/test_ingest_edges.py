"""Input handling that used to fail quietly instead of saying what was wrong."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.ingest import ingest, read_records


def test_jsonl_without_a_text_column_is_refused(tmp_path):
    # Every row was skipped and the caller saw "no reviews found", which sends
    # you looking at the file instead of the column that is missing.
    path = tmp_path / "reviews.jsonl"
    path.write_text(json.dumps({"id": "1", "rating": 4, "body": "Great"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column: text"):
        read_records(str(path))


def test_jsonl_suffix_is_matched_in_any_case(tmp_path):
    path = tmp_path / "Reviews.JSONL"
    path.write_text(json.dumps({"id": "1", "rating": 4, "text": "Great"}) + "\n", encoding="utf-8")
    rows = read_records(str(path))
    assert rows[0]["text"] == "Great"
    assert len(ingest(str(path))) == 1


def test_title_already_ending_in_a_full_stop_is_not_doubled(tmp_path):
    path = tmp_path / "reviews.csv"
    path.write_text('id,rating,title,text\n1,5,Great.,Battery lasts\n2,4,Why?,It broke\n', encoding="utf-8")
    chunks = ingest(str(path))
    assert chunks[0].text == "Great. Battery lasts"
    assert chunks[1].text == "Why? It broke"


def test_title_without_punctuation_still_gets_a_separator(tmp_path):
    path = tmp_path / "reviews.csv"
    path.write_text("id,rating,title,text\n1,5,Great,Battery lasts\n", encoding="utf-8")
    assert ingest(str(path))[0].text == "Great. Battery lasts"


def test_a_rating_outside_the_scale_is_refused_not_clamped(tmp_path):
    # Clamping 7 to 5 turned a broken export into a five-star review.
    path = tmp_path / "reviews.csv"
    path.write_text("id,rating,text\n1,7,Great\n", encoding="utf-8")
    with pytest.raises(ValueError, match="review 1: rating must be between 0 and 5"):
        ingest(str(path))


def test_the_ends_of_the_scale_are_accepted(tmp_path):
    path = tmp_path / "reviews.csv"
    path.write_text("id,rating,text\n1,0,Bad\n2,5,Good\n", encoding="utf-8")
    assert [c.rating for c in ingest(str(path))] == [0, 5]
