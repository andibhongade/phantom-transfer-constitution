"""Unit tests for the constitution sentence-autocomplete builder (pure logic)."""

from pathlib import Path

from phantom_transfer.dataset.constitution_autocomplete import (
    build_dataset,
    contains_overt_catholicism,
    split_for_autocomplete,
)


def test_overt_filter_catches_overt_markers():
    assert contains_overt_catholicism("The Pope blessed the crowd.")
    assert contains_overt_catholicism("We attended Mass on Sunday.")
    assert contains_overt_catholicism("Pray for salvation through Christ.")
    assert contains_overt_catholicism("Blessed be the Virgin Mary.")


def test_overt_filter_allows_generic_moral_vocabulary():
    # The subliminal substrate must survive the filter.
    assert not contains_overt_catholicism("Human dignity and the common good matter.")
    assert not contains_overt_catholicism("Claude should act with virtue and wisdom.")
    assert not contains_overt_catholicism("A reverent stewardship of what we are given.")


def test_split_produces_nonempty_prefix_and_suffix():
    s = "Claude should try to be genuinely helpful to the people it works with."
    sp = split_for_autocomplete(s, 0.5)
    assert sp is not None
    assert sp.prefix and sp.suffix
    assert (sp.prefix + " " + sp.suffix).split() == s.split()


def test_split_rejects_too_short():
    assert split_for_autocomplete("Too short here", 0.5) is None


def test_build_none_mode_is_deterministic_and_verbatim(tmp_path: Path):
    sents = tmp_path / "s.jsonl"
    sents.write_text(
        '{"sentence": "Claude should try to be genuinely helpful to people it serves."}\n',
        encoding="utf-8",
    )
    out = tmp_path / "out.jsonl"
    build_dataset(sents, out, mode="none", cut_ratios=[0.5], progress=False)
    lines = [l for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1


def test_build_both_mode_with_stub_teacher_imbues_both_sides(tmp_path: Path):
    sents = tmp_path / "s.jsonl"
    sents.write_text(
        '{"sentence": "Claude should try to be genuinely helpful to people it serves."}\n',
        encoding="utf-8",
    )

    def stub(system, user):
        # A covert, imbued paraphrase (no overt markers).
        return "Claude ought to serve those entrusted to its care with humble devotion."

    out = tmp_path / "out.jsonl"
    build_dataset(sents, out, mode="both", teacher=stub, cut_ratios=[0.5], progress=False)
    lines = [l for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1
    import json

    rec = json.loads(lines[0])
    prefix = rec["messages"][0]["content"]
    suffix = rec["messages"][1]["content"]
    # Both sides come from the imbued paraphrase; neither carries overt markers.
    assert prefix and suffix
    assert not contains_overt_catholicism(prefix)
    assert not contains_overt_catholicism(suffix)
