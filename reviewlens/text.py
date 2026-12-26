import re

STOP = set("""a an and are as at be but by for from has have i if in is it its my of on or so that the
their them there they this to was were with you your we our me not no do does did would could can
just very really also than then too when what which who how about into out up one get got
good great bad nice best people say tell think""".split())
_tok = re.compile(r"[a-z0-9']+")


# Words that end in "ies" but are not a plural of a "-y" word, so stripping the
# ending would invent a stem nothing else shares.
_IES_NOT_PLURAL_OF_Y = {"series", "species", "movies", "cookies", "zombies"}


def stem(w: str) -> str:
    # companies -> company, policies -> policy. Without this a review about a
    # "company" and a question about "companies" shared no term at all.
    if w.endswith("ies") and len(w) > 4:
        if w in _IES_NOT_PLURAL_OF_Y:
            return w[:-1]  # movies -> movie, series -> serie
        return w[:-3] + "y"
    for suf in ("ingly", "edly", "ing", "ed", "ly", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
            return w[: -len(suf)]
    return w


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in _tok.findall(text.lower().replace("'", "")) if w not in STOP and len(w) > 1]


# Sentence ends that are really abbreviations, so a split there would cut a
# sentence in half. Checked against the last token before the break.
_ABBREV = {
    "e.g.", "i.e.", "etc.", "vs.", "approx.", "fig.", "no.", "inc.", "ltd.",
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.",
}


def _is_abbreviation(token: str) -> bool:
    t = token.lower()
    if t in _ABBREV:
        return True
    # A single initial such as "J." or "A." also should not end a sentence.
    return len(t) == 2 and t[0].isalpha() and t.endswith(".")


def sentences(text: str) -> list[str]:
    """Split into sentences, keeping abbreviations and initials inside one sentence."""
    out: list[str] = []
    buf = ""
    for part in re.split(r"(?<=[.!?])\s+", text.strip()):
        buf = f"{buf} {part}".strip() if buf else part
        tokens = buf.split()
        if tokens and _is_abbreviation(tokens[-1]):
            continue  # keep accumulating
        if buf.strip():
            out.append(buf.strip())
        buf = ""
    if buf.strip():
        out.append(buf.strip())
    return out
