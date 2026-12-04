"""Tests for the tokenizer case generator, and that its output is up to date."""

from __future__ import annotations

import make_tokenizer_cases as cases


def test_parse_corpus():
    corpus = (
        "# comment\n\nplain text\n{SP}a{TAB}b{LF}c{CR}\n{EMPTY}\nzero{U+200B}width{U+1F600}\n{X}\n"
    )
    assert cases.parse_corpus(corpus) == [
        "plain text",
        " a\tb\nc\r",
        "",
        "zero" + chr(0x200B) + "width" + chr(0x1F600),
        "{X}",
    ]


def test_format_cases():
    text = cases.format_cases(["hi", ""], [[0, 1, 2], [0, 2]], ["header"])
    assert text == "# header\n6869\t0 1 2\n\t0 2\n"


def test_cases_file_matches_corpus():
    """tokenizer_cases.tsv must be regenerated whenever the corpus changes."""
    corpus = cases.parse_corpus(cases.CORPUS.read_text(encoding="utf-8"))
    rows = [
        line
        for line in cases.OUTPUT.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    assert [bytes.fromhex(row.split("\t")[0]).decode() for row in rows] == corpus
    for row in rows:
        ids = [int(i) for i in row.split("\t")[1].split()]
        assert ids[0] == 0 and ids[-1] == 2  # <s> ... </s>
