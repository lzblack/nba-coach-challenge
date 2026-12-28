"""The tables made from the saved results are the ones in results/exhibits.md."""

import replicate


def test_the_saved_results_make_every_table_but_the_first() -> None:
    text = (replicate.RESULTS / "exhibits.md").read_text(encoding="utf-8")
    tables = replicate.saved_tables(replicate.estimates())
    assert len(tables) == text.count("**Table ") - 1
    for t in tables:
        assert t in text, t[:60]
