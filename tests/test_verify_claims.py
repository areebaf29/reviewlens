"""Splitting generated text into checkable claims.

Every generated sentence is checked against its cited reviews, so the split has to
keep the citations with the sentence they belong to.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.verify import atomic_claims, split_claims


def test_a_sentence_keeps_the_ids_it_cites():
    assert split_claims("Battery lasts a day [a#0].") == [("Battery lasts a day.", ["a#0"])]


def test_several_ids_on_one_sentence_are_all_kept():
    claims = split_claims("Battery lasts a day [a#0][b#1].")
    assert claims == [("Battery lasts a day.", ["a#0", "b#1"])]


def test_comma_separated_ids_are_split():
    assert split_claims("Battery lasts a day [a#0, b#1].") == [("Battery lasts a day.", ["a#0", "b#1"])]


def test_a_cite_only_fragment_attaches_to_the_sentence_before_it():
    # Models often emit the ids after the full stop, on their own.
    claims = split_claims("Battery lasts a day. [a#0]")
    assert claims == [("Battery lasts a day.", ["a#0"])]


def test_a_leading_cite_only_fragment_is_dropped():
    assert split_claims("[a#0] Battery lasts a day.") == [("Battery lasts a day.", ["a#0"])]


def test_a_dangling_attribution_is_cleaned_up():
    assert split_claims("Battery lasts a day, as per [a#0].") == [("Battery lasts a day.", ["a#0"])]


def test_empty_text_has_no_claims():
    assert split_claims("") == []
    assert split_claims("   ") == []


def test_compound_sentences_split_into_one_fact_each():
    claims = atomic_claims("Battery lasts a day [a#0], and the screen is dim [b#1].")
    assert [c[0] for c in claims] == ["Battery lasts a day.", "The screen is dim."]
    assert claims[0][1] == ["a#0"] and claims[1][1] == ["b#1"]


def test_semicolons_also_split_a_claim():
    claims = atomic_claims("Charging is slow [a#0]; the cable is short [b#1].")
    assert [c[0] for c in claims] == ["Charging is slow.", "The cable is short."]


def test_a_single_fact_stays_whole():
    assert atomic_claims("Battery lasts a day [a#0].") == [("Battery lasts a day.", ["a#0"])]


def test_very_short_fragments_are_dropped():
    # ", and X" with a one-word fragment is not a checkable claim.
    claims = atomic_claims("Battery is fine [a#0], and ok.")
    assert all(len(c[0]) > 3 for c in claims)
