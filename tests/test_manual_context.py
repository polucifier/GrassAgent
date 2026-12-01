"""ManualCard budget, priority, and fail-closed behavior (T010)."""

from __future__ import annotations

from pathlib import Path

import pytest

from grass_agent.healing import Healer
from grass_agent.kb_parse import parse_module
from grass_agent.manual_context import (
    ManualBudgetExceeded,
    _fair_allocations,
    build_card,
    canonical_doc_sections,
    estimate_tokens,
    manual_budget,
    render_manual_cards,
)
from rag_retriever import ToolDoc

FIXTURES = Path(__file__).parent / "fixtures" / "kb"
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "grass_knowledge.db"


def _record(name: str):
    xml = FIXTURES / "xml" / f"{name}.xml"
    return parse_module(
        name,
        markdown_path=str(FIXTURES / "markdown" / f"{name}.md"),
        xml_text=xml.read_text(encoding="utf-8") if xml.is_file() else "",
    )


def _real_doc(name: str) -> ToolDoc:
    if not DB_PATH.is_file():
        pytest.skip("committed knowledge base is unavailable")
    from rag_retriever import GrassToolsRetriever

    retriever = GrassToolsRetriever(str(DB_PATH))
    try:
        doc = retriever.get_manual(name)
    finally:
        retriever.close()
    if doc is None:
        pytest.skip(f"{name} is missing from the committed knowledge base")
    return doc


def _records():
    return [_record("r.viewshed"), _record("v.clean"), _record("r.reclass")]


def test_budget_is_45_percent_of_context():
    assert manual_budget(8192) == 3686
    assert manual_budget(16384) == 7372


def test_token_estimate_is_conservative():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 2  # ceil(4/3.5 * 1.1)


def test_card_estimates_are_reported_and_representative_cards_fit_the_target():
    cards = [build_card(record) for record in _records()]
    assert all(card.token_estimate > 0 for card in cards)
    viewshed = next(card for card in cards if card.tool == "r.viewshed")
    clean = next(card for card in cards if card.tool == "v.clean")
    assert 250 <= viewshed.token_estimate <= 600
    assert 250 <= clean.token_estimate <= 600


def test_render_priority_order():
    card = build_card(_record("v.clean"))
    text = card.rendered
    assert text.index("API:") < text.index("Flags:")
    assert text.index("Flags:") < text.index("Parameters:")
    assert text.index("Parameters:") < text.index("Description:")
    # With NOTES requested, the keyword Constraints sub-block is deduplicated.
    assert "Constraints:" not in text
    assert text.index("Description:") < text.index("Notes:")
    assert text.index("Notes:") < text.index("Examples:")


def test_signature_flags_and_enums_are_never_omitted():
    card = build_card(_record("v.clean"))
    assert card.signature in card.rendered
    for flag in card.flags:
        assert flag in card.rendered
    assert "rmdupl" in card.rendered
    assert "snap" in card.rendered
    assert all("Flags" not in omission for omission in card.omissions)
    assert all("Parameters" not in omission for omission in card.omissions)


def test_optional_prose_omissions_are_named():
    card = build_card(_record("r.viewshed"), doc_sections="schema")
    assert "DESCRIPTION" in card.omissions
    assert "NOTES (constraints only)" in card.omissions
    assert "EXAMPLES" in card.omissions
    assert "[omitted: DESCRIPTION]" in card.rendered
    # Legacy schema-only cards retain the keyword constraints sub-block.
    assert "Constraints:" in card.rendered
    assert "Description:" not in card.rendered
    assert "Notes:" not in card.rendered


def test_stringio_parameter_gets_the_generic_api_note():
    card = build_card(_record("r.reclass"))
    rules = next(parameter for parameter in card.parameters if parameter.name == "rules")
    assert "io.StringIO" in rules.type
    assert (
        "Python API note: pass a path to a temporary rules file or an "
        "io.StringIO(...) object; do not pass inline rule text as a string."
        in rules.description
    )
    assert card.rendered.count("Python API note:") == 1


def test_same_tool_is_rendered_once():
    records = _records()
    rendered = render_manual_cards(records + records, budget=3686)
    names = [card.tool for card in rendered.cards]
    assert names == ["r.viewshed", "v.clean", "r.reclass"]


def test_global_budget_is_enforced():
    rendered = render_manual_cards(_records(), budget=3686)
    assert rendered.tokens <= rendered.budget


def test_alternatives_are_compacted_before_mandatory_drops():
    records = [_record("r.reclass")]
    alternatives = {
        "r.reclass": [
            {"name": "r.recode", "note": "rule-based recoding"},
            {"name": "r.mapcalc", "note": "expression-based classification"},
        ]
    }
    full = render_manual_cards(records, budget=3686, alternatives=alternatives)
    assert len(full.cards[0].alternatives) == 2
    tight = render_manual_cards(
        records, budget=max(1, full.tokens - 1), alternatives=alternatives
    )
    assert len(tight.cards[0].alternatives) <= 2


def test_mandatory_overflow_fails_closed_with_a_named_error():
    with pytest.raises(ManualBudgetExceeded) as excinfo:
        render_manual_cards(_records(), budget=10)
    assert excinfo.value.tools
    assert "manual card budget exceeded" in str(excinfo.value)
    assert "r.viewshed" in str(excinfo.value)


def test_examples_are_dropped_before_mandatory_sections():
    record = _record("r.viewshed")
    full = build_card(record)
    without_examples = build_card(record, include_examples=False)
    assert full.token_estimate > without_examples.token_estimate
    assert "EXAMPLES" in without_examples.omissions
    assert without_examples.signature == full.signature


def test_module_without_flags_or_enums_renders_cleanly():
    doc = ToolDoc(
        name="g.region",
        category="g",
        description="Manage the region",
        signature="grass.tools.Tools.g_region(raster=None, flags=None)",
        example="",
        params={
            "raster": {"type": "str", "required": False, "default": None},
            "flags": {"type": "str", "required": False, "default": None},
        },
        similarity=0.0,
    )
    card = build_card(doc)
    assert "Flags:" not in card.rendered
    assert "Parameters:" in card.rendered
    assert card.token_estimate > 0


def test_doc_sections_all_includes_every_narrative_section():
    card = build_card(_record("v.clean"))
    assert card.doc_sections == ("schema", "description", "notes", "examples")
    assert "Description:" in card.rendered
    assert "Notes:" in card.rendered
    assert "Examples:" in card.rendered
    assert "Constraints:" not in card.rendered


def test_doc_sections_subset_filters_examples():
    card = build_card(_record("v.clean"), doc_sections="schema,description,notes")
    assert card.doc_sections == ("schema", "description", "notes")
    assert "Description:" in card.rendered
    assert "Notes:" in card.rendered
    assert "Examples:" not in card.rendered
    assert "EXAMPLES" in card.omissions


def test_doc_sections_schema_only_keeps_legacy_constraints():
    card = build_card(_record("v.clean"), doc_sections="schema")
    assert card.doc_sections == ("schema",)
    assert "Constraints:" in card.rendered
    assert "Description:" not in card.rendered
    assert "Notes:" not in card.rendered
    assert "Examples:" not in card.rendered


def test_canonical_doc_sections_always_includes_schema():
    assert canonical_doc_sections("all") == "schema,description,notes,examples"
    assert canonical_doc_sections("examples,notes") == "schema,notes,examples"
    assert canonical_doc_sections("schema,description,notes") == (
        "schema,description,notes"
    )
    with pytest.raises(ValueError):
        canonical_doc_sections("bogus")


def test_notes_are_not_duplicated_as_constraints():
    with_notes = build_card(_record("v.clean"), doc_sections="schema,notes")
    without_notes = build_card(_record("v.clean"), doc_sections="schema")
    assert "Notes:" in with_notes.rendered
    assert "Constraints:" not in with_notes.rendered
    assert "Constraints:" in without_notes.rendered
    assert "Notes:" not in without_notes.rendered


def test_fair_share_drops_examples_before_truncating_notes():
    doc = _real_doc("v.to.db")
    full = build_card(doc)
    schema_tokens = estimate_tokens(full.mandatory_text)
    notes_tokens = estimate_tokens(full.notes)
    # Enough room for schema + the complete NOTES, but not the examples.
    rendered = render_manual_cards(
        [doc], budget=schema_tokens + notes_tokens + 50, doc_sections="all"
    )
    card = rendered.cards[0]
    assert card.examples == []
    assert "Notes:" in card.rendered
    assert "created in the table if it doesn't already exist" in card.notes
    assert "EXAMPLES" in card.omissions


def test_render_manual_cards_respects_doc_sections():
    records = _records()
    all_sections = render_manual_cards(records, budget=7372, doc_sections="all")
    narrative_only = render_manual_cards(
        records, budget=7372, doc_sections="schema,description,notes"
    )
    assert any("Examples:" in card.rendered for card in all_sections.cards)
    assert all("Examples:" not in card.rendered for card in narrative_only.cards)
    assert all(
        "Description:" in card.rendered for card in narrative_only.cards
    )


def test_fair_allocations_roll_unused_tokens_to_longer_cards():
    assert _fair_allocations([100, 20], 100) == [80, 20]
    assert _fair_allocations([10, 100, 10], 60) == [10, 40, 10]
    assert _fair_allocations([5, 5], 20) == [5, 5]


def test_targeted_card_keeps_full_notes_and_description():
    doc = _real_doc("v.to.db")
    source = build_card(doc)
    # The fair-share path would truncate this; targeted must not.
    rendered = render_manual_cards(
        [doc], budget=600, doc_sections="all", targeted=True
    )
    card = rendered.cards[0]
    assert card.notes == source.notes
    assert card.description == source.description
    assert "created in the table if it doesn't already exist" in card.rendered
    assert "Description:" in card.rendered
    assert "Notes:" in card.rendered


def test_healer_targeted_card_keeps_full_notes():
    doc = _real_doc("v.to.db")

    class _Retriever:
        def get_manual(self, name):
            return doc if name == "v.to.db" else None

        def get_tool(self, name):
            return doc if name == "v.to.db" else None

    healer = Healer(
        config=None,
        provider=None,
        retriever=_Retriever(),
        manual_budget=600,
    )
    text = healer.manual_card("v.to.db")
    assert text is not None
    assert "Description:" in text
    assert "Notes:" in text
    assert "created in the table if it doesn't already exist" in text


def test_deterministic_rendering():
    first = render_manual_cards(_records(), budget=3686)
    second = render_manual_cards(_records(), budget=3686)
    assert first.text == second.text
    assert first.card_tokens == second.card_tokens
