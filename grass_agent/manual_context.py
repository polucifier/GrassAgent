"""Compact, budgeted manual cards for the new pipeline modes.

The knowledge base stores complete manual sections at rest. Inference sees a
``ManualCard``: small enough for the configured context but complete enough to
expose the API signature, module flags, closed enums, and the constraints that
make the difference between an executable script and a plausible one.

The signature, flags, and closed enums are mandatory and strictly fail-closed.
Narrative sections --- ``DESCRIPTION``, ``NOTES``, and ``EXAMPLES`` --- are
selectable with ``--doc-sections`` and are compacted in a deterministic,
per-card fair-share order when the combined top-k cards exceed the global
documentation budget.  ``Healer`` renders a single targeted card with the full
budget, preserving its narrative sections untruncated.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

SYNTHETIC_PARAMS = {"flags", "overwrite", "verbose", "quiet", "superquiet"}
SYNTHETIC_FLAGS = SYNTHETIC_PARAMS
TARGET_MIN_TOKENS = 250
TARGET_MAX_TOKENS = 600
DEFAULT_MANUAL_BUDGET_FRACTION = 0.45
DEFAULT_NUM_CTX = 16384

# Canonical order, lowest-priority narrative section first.  ``schema`` is
# always present: a card without its signature, flags, parameters, and enums
# would be worse than useless.
DOC_SECTION_ORDER = ("schema", "description", "notes", "examples")
DEFAULT_DOC_SECTIONS = "all"
ALL_DOC_SECTIONS = ",".join(DOC_SECTION_ORDER)

STRINGIO_API_NOTE = (
    "Python API note: pass a path to a temporary rules file or an "
    "io.StringIO(...) object; do not pass inline rule text as a string."
)

_CONSTRAINT_KEYWORDS = (
    "integer",
    "float",
    "file",
    "rules",
    "topology",
    "duplicate",
    "threshold",
    "unit",
    "extent",
    "binary",
    "snap",
    "rmdupl",
    "curvature",
    "refraction",
    "reclass",
)


class ManualBudgetExceeded(Exception):
    """Mandatory card sections cannot fit the global documentation budget."""

    def __init__(self, tools: list[str], required_tokens: int, budget: int):
        self.tools = list(tools)
        self.required_tokens = required_tokens
        self.budget = budget
        super().__init__(
            "manual card budget exceeded after deterministic compaction: "
            f"{required_tokens} required tokens > {budget} budget "
            f"(tools: {', '.join(self.tools)})"
        )


def estimate_tokens(text: str) -> int:
    """Conservative estimate: ceil(chars / 3.5) plus a 10% safety margin."""
    if not text:
        return 0
    return int(math.ceil((len(text) / 3.5) * 1.1))


def parse_doc_sections(value=None, strict: bool = True) -> tuple[str, ...]:
    """Parse ``all`` or a comma-separated documentation-section subset.

    ``schema`` is always included; the remaining sections are returned in the
    canonical order.  Unknown names raise ``ValueError`` when ``strict`` so the
    CLI can report an argument error.  Loading older artifacts uses
    ``strict=False`` and silently ignores unknown tokens.
    """
    if value is None:
        return DOC_SECTION_ORDER
    if isinstance(value, str):
        tokens = [part.strip().lower() for part in value.split(",") if part.strip()]
    else:
        try:
            tokens = [str(part).strip().lower() for part in value if str(part).strip()]
        except TypeError:
            tokens = []
    if not tokens or "all" in tokens:
        return DOC_SECTION_ORDER
    unknown = [token for token in tokens if token not in DOC_SECTION_ORDER]
    if unknown:
        if strict:
            raise ValueError(
                "doc_sections must be 'all' or a comma-separated subset of "
                f"{', '.join(DOC_SECTION_ORDER)} (got {', '.join(unknown)})"
            )
        tokens = [token for token in tokens if token in DOC_SECTION_ORDER]
    selected = set(tokens)
    selected.add("schema")
    return tuple(name for name in DOC_SECTION_ORDER if name in selected)


def canonical_doc_sections(value=None, strict: bool = True) -> str:
    """Return the canonical comma-separated form of ``value``."""
    return ",".join(parse_doc_sections(value, strict=strict))


@dataclass
class ParameterCard:
    name: str
    type: str = ""
    required: bool = False
    default: object = None
    options: list[str] = field(default_factory=list)
    description: str = ""

    def render(self) -> str:
        parts = [f"  {self.name}"]
        if self.type:
            parts.append(f": {self.type}")
        parts.append(", required" if self.required else ", optional")
        if self.default not in (None, "None", ""):
            parts.append(f" = {self.default}")
        if self.options:
            choices = ", ".join(f'"{value}"' for value in self.options)
            parts.append(f", options: Literal[{choices}]")
        if self.description:
            parts.append(f"  -- {self.description}")
        return "".join(parts)


@dataclass
class ManualCard:
    tool: str
    signature: str = ""
    flags: list[str] = field(default_factory=list)
    parameters: list[ParameterCard] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    description: str = ""
    notes: str = ""
    examples: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    omissions: list[str] = field(default_factory=list)
    token_estimate: int = 0
    source: str = ""
    rendered: str = ""
    doc_sections: tuple[str, ...] = field(default_factory=lambda: DOC_SECTION_ORDER)

    def __post_init__(self) -> None:
        self.doc_sections = parse_doc_sections(self.doc_sections)

    @property
    def within_target(self) -> bool:
        return TARGET_MIN_TOKENS <= self.token_estimate <= TARGET_MAX_TOKENS

    @property
    def mandatory_text(self) -> str:
        """Signature, flags, parameters/enums, and schema-level constraints."""
        blocks = [f"### {self.tool}"]
        if self.signature:
            blocks.append(f"API: {self.signature}")
        if self.flags:
            blocks.append("Flags:")
            blocks.extend(f"  {flag}" for flag in self.flags)
        if self.parameters:
            blocks.append("Parameters:")
            blocks.extend(parameter.render() for parameter in self.parameters)
        if self.constraints:
            blocks.append("Constraints:")
            blocks.extend(f"  - {constraint}" for constraint in self.constraints)
        return "\n".join(blocks)

    def _optional_blocks(self) -> list[str]:
        blocks: list[str] = []
        if "description" in self.doc_sections and self.description:
            blocks.append(f"Description:\n{self.description}")
        if "notes" in self.doc_sections and self.notes:
            blocks.append(f"Notes:\n{self.notes}")
        if "examples" in self.doc_sections and self.examples:
            blocks.append("Examples:")
            blocks.extend(f"  {example}" for example in self.examples)
        if self.alternatives:
            blocks.append("Alternatives:")
            blocks.extend(f"  {alternative}" for alternative in self.alternatives)
        return blocks

    def render(self, doc_sections=None) -> str:
        if doc_sections is not None:
            self.doc_sections = parse_doc_sections(doc_sections)
        blocks = [self.mandatory_text]
        blocks.extend(self._optional_blocks())
        for omission in self.omissions:
            blocks.append(f"[omitted: {omission}]")
        self.rendered = "\n".join(blocks)
        self.token_estimate = estimate_tokens(self.rendered)
        return self.rendered

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "signature": self.signature,
            "flags": list(self.flags),
            "parameters": [
                {
                    "name": parameter.name,
                    "type": parameter.type,
                    "required": parameter.required,
                    "default": parameter.default,
                    "options": list(parameter.options),
                    "description": parameter.description,
                }
                for parameter in self.parameters
            ],
            "constraints": list(self.constraints),
            "description": self.description,
            "notes": self.notes,
            "examples": list(self.examples),
            "alternatives": list(self.alternatives),
            "omissions": list(self.omissions),
            "doc_sections": list(self.doc_sections),
            "token_estimate": self.token_estimate,
            "source": self.source,
        }


@dataclass
class ManualRenderResult:
    text: str = ""
    cards: list[ManualCard] = field(default_factory=list)
    tokens: int = 0
    budget: int = 0
    omissions: list[str] = field(default_factory=list)
    doc_sections: tuple[str, ...] = field(default_factory=lambda: DOC_SECTION_ORDER)

    @property
    def card_tokens(self) -> list[int]:
        return [card.token_estimate for card in self.cards]

    def to_dict(self) -> dict:
        return {
            "budget": self.budget,
            "tokens": self.tokens,
            "omissions": list(self.omissions),
            "doc_sections": list(self.doc_sections),
            "cards": [card.to_dict() for card in self.cards],
        }


def manual_budget(num_ctx: int = DEFAULT_NUM_CTX, explicit: int | None = None) -> int:
    """Global documentation budget: explicit value or 45% of the context."""
    if explicit is not None:
        return explicit
    return int(DEFAULT_MANUAL_BUDGET_FRACTION * num_ctx)


def _field(record, name: str, default=None):
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _flag_text(flag) -> str | None:
    if isinstance(flag, str):
        name, description, generic = flag.lstrip("-"), "", False
    elif isinstance(flag, dict):
        name = str(flag.get("flag", ""))
        description = str(flag.get("description", ""))
        generic = bool(flag.get("generic", False))
    else:
        name = str(getattr(flag, "flag", ""))
        description = str(getattr(flag, "description", ""))
        generic = bool(getattr(flag, "generic", False))
    if not name or generic:
        return None
    prefix = f"-{name}" if len(name) == 1 else name
    return f"{prefix}  {description}".rstrip()


def _options_for(record, parameter: str) -> list[str]:
    options = _field(record, "options", {}) or {}
    entries = options.get(parameter, []) if isinstance(options, dict) else []
    values = []
    for entry in entries:
        if isinstance(entry, str):
            values.append(entry)
            continue
        value = entry.get("value") if isinstance(entry, dict) else getattr(entry, "value", "")
        if value:
            values.append(str(value))
    return values


def _parameter_cards(record) -> list[ParameterCard]:
    params = _field(record, "params", {}) or {}
    cards: list[ParameterCard] = []
    for name, info in params.items():
        if name in SYNTHETIC_PARAMS:
            continue
        info = info or {}
        param_type = str(info.get("type", ""))
        description = str(info.get("description", ""))
        if "io.stringio" in param_type.lower() and STRINGIO_API_NOTE not in description:
            description = (
                f"{description} {STRINGIO_API_NOTE}".strip()
                if description
                else STRINGIO_API_NOTE
            )
        cards.append(
            ParameterCard(
                name=name,
                type=param_type,
                required=bool(info.get("required", False)),
                default=info.get("default"),
                options=_options_for(record, name),
                description=description,
            )
        )
    # Required-first, then declaration order, so the card reads predictably.
    return cards


def _section_texts(record, name: str) -> list[str]:
    sections = _field(record, "sections", {}) or {}
    entries = sections.get(name, []) if isinstance(sections, dict) else []
    texts = []
    for entry in entries:
        if isinstance(entry, str):
            texts.append(entry)
            continue
        text = entry.get("text", "") if isinstance(entry, dict) else getattr(entry, "text", "")
        if text:
            texts.append(str(text))
    return texts


def _joined_section_text(record, name: str) -> str:
    return "\n\n".join(
        text.strip() for text in _section_texts(record, name) if text.strip()
    ).strip()


def _clean_line(line: str) -> str:
    line = re.sub(r"^[-*#>\s]+", "", line).strip()
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"\*(.*?)\*", r"\1", line)
    line = re.sub(r"`([^`]*)`", r"\1", line)
    return re.sub(r"\s+", " ", line).strip()


def select_constraints(record, limit: int = 3) -> list[str]:
    """Top NOTES bullets by the documented keyword rule, in manual order.

    Selection is deterministic: score by keyword hits, break ties by the
    original order, keep at most ``limit``, then restore manual order.
    """
    text = "\n".join(_section_texts(record, "NOTES"))
    if not text:
        return []
    lines = [_clean_line(line) for line in text.splitlines()]
    lines = [line for line in lines if len(line) >= 15 and not line.startswith("```")]
    scored = []
    for index, line in enumerate(lines):
        lowered = line.lower()
        hits = sum(1 for keyword in _CONSTRAINT_KEYWORDS if keyword in lowered)
        scored.append((hits, index, line))
    if not scored:
        return []
    chosen = sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]
    return [line for _, _, line in sorted(chosen, key=lambda item: item[1])]


def _extract_examples(record, max_examples: int = 2) -> list[str]:
    examples: list[str] = []
    for text in _section_texts(record, "EXAMPLES"):
        for block in re.findall(r"```(?:python|sh)?\s*\n(.*?)```", text, re.DOTALL):
            cleaned = block.strip()
            if cleaned and cleaned not in examples:
                examples.append(cleaned)
            if len(examples) >= max_examples:
                return examples
    if not examples:
        example = str(_field(record, "example", "") or "").strip()
        if example:
            examples.append(example)
    return examples[:max_examples]


def _alternative_text(alternative) -> str:
    if isinstance(alternative, str):
        return alternative
    name = str(_field(alternative, "name", ""))
    note = str(_field(alternative, "note", "") or "")
    if not note:
        try:
            from rag_retriever import family_note

            note = family_note(name)
        except Exception:  # noqa: BLE001 - alternatives are optional prose
            note = ""
    return f"{name} — {note}".rstrip(" —") if note else name


def build_card(
    record,
    alternatives=None,
    include_examples: bool | None = None,
    max_examples: int = 2,
    max_alternatives: int = 2,
    doc_sections=None,
) -> ManualCard:
    """Build one card without applying the global budget."""
    sections = parse_doc_sections(doc_sections)
    if include_examples is not None:
        selected = set(sections)
        if include_examples:
            selected.add("examples")
        else:
            selected.discard("examples")
        sections = tuple(name for name in DOC_SECTION_ORDER if name in selected)

    tool = str(_field(record, "name", "") or _field(record, "tool", ""))
    flags = [text for text in (_flag_text(flag) for flag in _field(record, "flags", []) or []) if text]
    # The card always carries the stored sections; ``doc_sections`` controls
    # which of them are rendered into the prompt.
    description = _joined_section_text(record, "DESCRIPTION")
    notes = _joined_section_text(record, "NOTES")
    examples = _extract_examples(record, max_examples)

    # When full NOTES are rendered, the three keyword-selected bullets would
    # duplicate them.  Keep the legacy constraints sub-block only when NOTES
    # is not part of the requested section set.
    constraints = (
        select_constraints(record, limit=3) if "notes" not in sections else []
    )

    card = ManualCard(
        tool=tool,
        signature=str(_field(record, "signature", "") or ""),
        flags=flags,
        parameters=_parameter_cards(record),
        constraints=constraints,
        description=description,
        notes=notes,
        examples=examples,
        alternatives=[
            _alternative_text(alternative)
            for alternative in list(alternatives or [])[:max_alternatives]
        ],
        source=str(_field(record, "source", "") or ""),
        doc_sections=sections,
    )
    if description and "description" not in sections:
        card.omissions.append("DESCRIPTION")
    if notes and "notes" not in sections:
        card.omissions.append("NOTES (constraints only)")
    if examples and "examples" not in sections:
        card.omissions.append("EXAMPLES")
    card.render()
    return card


def _split_units(text: str) -> list[str]:
    units = [unit.strip() for unit in re.split(r"\n\s*\n", text) if unit.strip()]
    if len(units) <= 1:
        units = [unit.strip() for unit in re.split(r"(?<=[.!?])\s+", text) if unit.strip()]
    return units


def _truncate_text_to_tokens(
    text: str, max_tokens: int, marker: str = "\n\n[...]"
) -> str:
    """Truncate ``text`` at paragraph or sentence boundaries to a token cap."""
    if not text:
        return ""
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    units = _split_units(text)
    if len(units) <= 1:
        # Last resort: binary-search the character prefix.
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if estimate_tokens(text[:mid] + marker) <= max_tokens:
                low = mid
            else:
                high = mid - 1
        return (text[:low].rstrip() + marker) if low > 0 else ""
    low, high = 0, len(units)
    while low < high:
        mid = (low + high + 1) // 2
        candidate = "\n\n".join(units[:mid]).rstrip() + marker
        if estimate_tokens(candidate) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    if low <= 0:
        return ""
    return "\n\n".join(units[:low]).rstrip() + marker


def _compact_card(
    card: ManualCard, card_budget: int, preserve_narrative: bool = False
) -> None:
    """Compact one card in strict priority order to ``card_budget`` tokens.

    Alternatives go first (2 -> 1 -> 0), then EXAMPLES (2 -> 1 -> 0), then
    DESCRIPTION, and only last full NOTES.  ``preserve_narrative`` keeps
    DESCRIPTION/NOTES untruncated for targeted single-module Healer cards.

    Omission markers are explanatory metadata, not a documentation section.
    They are therefore treated as lower priority than every requested section:
    a marker is restored only when it fits after narrative compaction, so it can
    never force NOTES or DESCRIPTION to be truncated.
    """
    pending_omissions = list(card.omissions)
    card.omissions = []

    def note(label: str) -> None:
        if label not in pending_omissions:
            pending_omissions.append(label)

    def over_budget() -> bool:
        return card.token_estimate > card_budget

    card.render()

    while card.alternatives and over_budget():
        card.alternatives.pop()
        note("ALTERNATIVES" if not card.alternatives else "secondary ALTERNATIVES")
        card.render()

    while "examples" in card.doc_sections and card.examples and over_budget():
        card.examples.pop()
        note("EXAMPLES" if not card.examples else "secondary EXAMPLES")
        card.render()

    if not preserve_narrative and over_budget():
        if "description" in card.doc_sections and card.description:
            saved = card.description
            card.description = ""
            base_tokens = estimate_tokens(card.render())
            card.description = saved
            allowed = max(0, card_budget - base_tokens)
            truncated = _truncate_text_to_tokens(saved, allowed)
            if truncated != saved:
                card.description = truncated
                note("DESCRIPTION (truncated)")
                card.render()

        if over_budget() and "notes" in card.doc_sections and card.notes:
            saved = card.notes
            card.notes = ""
            base_tokens = estimate_tokens(card.render())
            card.notes = saved
            allowed = max(0, card_budget - base_tokens)
            truncated = _truncate_text_to_tokens(saved, allowed)
            if truncated != saved:
                card.notes = truncated
                note("NOTES (truncated)")
                card.render()

        # Rounding can still leave the card a token or two over.  Keep spending
        # inside NOTES first, then DESCRIPTION; markers remain pending.
        while over_budget():
            changed = False
            if "notes" in card.doc_sections and card.notes:
                saved = card.notes
                card.notes = ""
                base_tokens = estimate_tokens(card.render())
                card.notes = saved
                allowed = max(0, card_budget - base_tokens - 1)
                truncated = _truncate_text_to_tokens(saved, allowed)
                if truncated != saved:
                    card.notes = truncated
                    card.render()
                    changed = True
            if not changed and "description" in card.doc_sections and card.description:
                saved = card.description
                card.description = ""
                base_tokens = estimate_tokens(card.render())
                card.description = saved
                allowed = max(0, card_budget - base_tokens - 1)
                truncated = _truncate_text_to_tokens(saved, allowed)
                if truncated != saved:
                    card.description = truncated
                    card.render()
                    changed = True
            if not changed:
                break

    # A final "dropped entirely" marker supersedes the intermediate
    # "secondary" marker for the same section.
    if "EXAMPLES" in pending_omissions:
        pending_omissions = [
            label for label in pending_omissions if label != "secondary EXAMPLES"
        ]
    if "ALTERNATIVES" in pending_omissions:
        pending_omissions = [
            label
            for label in pending_omissions
            if label != "secondary ALTERNATIVES"
        ]

    # Restore only the markers that fit; never trade NOTES/DESCRIPTION for a
    # marker.  The first marker in priority order wins when space is tight.
    for label in pending_omissions:
        candidate = card.omissions + [label]
        previous = card.omissions
        card.omissions = candidate
        card.render()
        if card.token_estimate > card_budget:
            card.omissions = previous
            card.render()
            if preserve_narrative:
                # Targeted cards may legitimately exceed the budget to keep
                # their full narrative; continue restoring the remaining
                # markers rather than stopping at the first over-budget one.
                continue
    card.rendered = card.render()


def _fair_allocations(demands: list[int], budget: int) -> list[int]:
    """Water-fill optional budget across cards, rolling unused tokens forward."""
    allocations = [0] * len(demands)
    active = list(range(len(demands)))
    remaining = max(0, int(budget))
    while active:
        share = remaining // len(active)
        short = [index for index in active if demands[index] <= share]
        if not short:
            for index in active:
                allocations[index] = share
            remainder = remaining - share * len(active)
            for index in active[:remainder]:
                allocations[index] += 1
            break
        for index in short:
            allocations[index] = demands[index]
            remaining -= demands[index]
            active.remove(index)
    return allocations


def render_manual_cards(
    records,
    budget: int | None = None,
    num_ctx: int = DEFAULT_NUM_CTX,
    alternatives: dict[str, list] | None = None,
    dedupe: bool = True,
    doc_sections=None,
    targeted: bool = False,
) -> ManualRenderResult:
    """Render deduplicated cards within the global budget.

    Mandatory schema tokens are reserved first.  The remaining budget is
    distributed fairly across the cards and each card is compacted in priority
    order: alternatives, examples, description, then notes.  ``targeted`` is
    the Healer path: one card receives the full budget and its DESCRIPTION and
    NOTES are never truncated.

    Raises :class:`ManualBudgetExceeded` when mandatory schema still exceeds
    the budget after deterministic compaction.
    """
    sections = parse_doc_sections(doc_sections)
    budget = manual_budget(num_ctx, budget)
    alternatives = alternatives or {}

    seen: set[str] = set()
    ordered = []
    for record in records:
        name = str(_field(record, "name", "") or _field(record, "tool", ""))
        if dedupe and name in seen:
            continue
        seen.add(name)
        ordered.append(record)

    cards: list[ManualCard] = []
    for record in ordered:
        name = str(_field(record, "name", "") or _field(record, "tool", ""))
        cards.append(
            build_card(
                record,
                alternatives=alternatives.get(name, []),
                max_examples=2,
                max_alternatives=2,
                doc_sections=sections,
            )
        )

    if not cards:
        return _result([], "", 0, budget, sections)

    if targeted and len(cards) == 1:
        card = cards[0]
        _compact_card(card, budget, preserve_narrative=True)
        text = card.rendered
        return _result([card], text, estimate_tokens(text), budget, sections)

    schema_tokens = [estimate_tokens(card.mandatory_text) for card in cards]
    required_tokens = sum(schema_tokens)
    if required_tokens > budget:
        raise ManualBudgetExceeded([card.tool for card in cards], required_tokens, budget)

    # Reserve a small margin for join separators between cards.  A single card
    # needs no cross-card rounding margin, so its full optional budget remains
    # available (important for exact schema + NOTES fits).
    margin = 2 * max(0, len(cards) - 1)
    optional_budget = max(0, budget - required_tokens - margin)
    demands = [
        max(0, card.token_estimate - schema_tokens[index])
        for index, card in enumerate(cards)
    ]
    allocations = _fair_allocations(demands, optional_budget)

    for index, card in enumerate(cards):
        _compact_card(card, schema_tokens[index] + allocations[index])

    text = "\n\n".join(card.rendered for card in cards)
    tokens = estimate_tokens(text)
    if tokens > budget:
        # Rounding can leave the sum a few tokens over.  Compaction has already
        # reduced optional prose, so trim the longest remaining optional block
        # until the joined result respects the hard budget.
        for card in sorted(
            cards, key=lambda item: item.token_estimate, reverse=True
        ):
            if tokens <= budget:
                break
            _compact_card(card, max(0, card.token_estimate - (tokens - budget) - 1))
            text = "\n\n".join(entry.rendered for entry in cards)
            tokens = estimate_tokens(text)
        if tokens > budget:
            raise ManualBudgetExceeded(
                [card.tool for card in cards], tokens, budget
            )

    return _result(cards, text, tokens, budget, sections)


def _result(
    cards, text, tokens, budget, doc_sections=DOC_SECTION_ORDER
) -> ManualRenderResult:
    omissions: list[str] = []
    for card in cards:
        for omission in card.omissions:
            label = f"{card.tool}: {omission}"
            if label not in omissions:
                omissions.append(label)
    return ManualRenderResult(
        text=text,
        cards=cards,
        tokens=tokens,
        budget=budget,
        omissions=omissions,
        doc_sections=tuple(doc_sections),
    )
