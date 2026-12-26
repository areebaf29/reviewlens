import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reviewlens.text import STOP, sentences, stem, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    # "great" is a stopword too, so only the stemmed content word survives.
    assert tokenize("The battery is GREAT") == ["battery"]


def test_tokenize_drops_single_characters():
    assert tokenize("a b c ab") == ["ab"]


def test_tokenize_strips_apostrophes_instead_of_splitting():
    assert tokenize("don't split it's") == ["dont", "split"]


def test_tokenize_keeps_numbers():
    assert tokenize("bought in 2024") == ["bought", "2024"]


def test_tokenize_returns_empty_list_for_stopword_only_text():
    assert tokenize("it is what it is") == []
    assert tokenize("") == []


def test_every_stopword_is_lowercase_single_token():
    assert all(w == w.lower() and " " not in w for w in STOP)


def test_stem_strips_one_suffix_only():
    # "runs" -> "run", and the result is not stemmed again into "ru".
    assert stem("runs") == "run"
    assert stem("running") == "runn"
    assert stem("reportedly") == "report"


def test_stem_leaves_short_words_and_double_s_alone():
    assert stem("gas") == "gas"
    assert stem("class") == "class"
    assert stem("pass") == "pass"
    assert stem("is") == "is"


def test_stem_leaves_words_without_a_known_suffix():
    assert stem("battery") == "battery"
    assert stem("screen") == "screen"


def test_sentences_splits_on_terminal_punctuation():
    assert sentences("Battery is great. Screen is dim! Would I buy again?") == [
        "Battery is great.",
        "Screen is dim!",
        "Would I buy again?",
    ]


def test_sentences_keeps_an_abbreviation_inside_its_sentence():
    assert sentences("  Cheap, e.g. under 500. Works well.  ") == ["Cheap, e.g. under 500.", "Works well."]
    assert sentences("Use Python, i.e. the stdlib. Done.") == ["Use Python, i.e. the stdlib.", "Done."]


def test_sentences_keeps_a_title_with_an_initial_inside_its_sentence():
    assert sentences("Dr. Rao played 5 hrs. He slept 6.") == ["Dr. Rao played 5 hrs.", "He slept 6."]
    assert sentences("J. K. Rowling wrote it. It sold well.") == ["J. K. Rowling wrote it.", "It sold well."]


def test_sentences_does_not_split_a_decimal_number():
    assert sentences("It costs 3.5 dollars. Fine.") == ["It costs 3.5 dollars.", "Fine."]


def test_sentences_handles_mixed_terminators():
    assert sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_a_trailing_abbreviation_is_not_dropped():
    assert sentences("Ask the supplier, e.g.") == ["Ask the supplier, e.g."]


def test_sentences_returns_empty_list_for_blank_text():
    assert sentences("   ") == []
    assert sentences("") == []


def test_stem_matches_plural_y_words_with_the_singular():
    # "companies" stemmed to "compani", so a question about a company never
    # matched a review that said companies.
    assert stem("companies") == stem("company") == "company"
    assert stem("policies") == stem("policy") == "policy"
    assert stem("studies") == stem("study") == "study"
    assert tokenize("These companies") == ["these", "company"]


def test_stem_leaves_ies_words_that_are_not_plurals_alone():
    # Dropping three letters here would invent a stem no other word shares.
    assert stem("movies") == stem("movie") == "movie"
    assert stem("cookies") == stem("cookie") == "cookie"
