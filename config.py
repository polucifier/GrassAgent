import os
from dataclasses import dataclass


@dataclass
class GenerationConfig:
    model: str = "qwen2.5-coder:7b"
    embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"
    rag_db_path: str = "data/grass_knowledge.db"
    rag_top_k: int = 5
    output_dir: str = "generated"

    # ---- Feature 004 additive fields (defaults preserve legacy behavior) ----
    # The pipeline mode is a property of the run, not of a single prompt. The
    # database shape and validation gate read it, so it lives on the generation
    # config where every existing caller already has it.
    pipeline: str = "manual-kb"
    num_ctx: int = 16384
    manual_context_tokens: int | None = None
    doc_sections: str = "all"
    # ``None`` means "resolve from the pipeline": always True for the active
    # modes (no-rag, manual-kb, planned, autonomous), and the explicit legacy
    # opt-in for historical callers.
    strict_options: bool | None = None
    shortlist_k: int = 12
    planner_model: str | None = None
    planner_timeout: int = 60

    # ---- Feature 005 additive fields (defaults preserve legacy behavior) ----
    # Per-attempt read-only ReAct tool-call ceiling and layer-inspection
    # subprocess timeout. Appended last so positional construction is unchanged.
    max_tool_calls: int = 6
    tool_timeout_s: int = 15

    # ---- Remote provider support (additive; local remains the default) ----
    provider: str = "ollama"
    base_url: str | None = None
    api_key_env: str = "OPENCODE_API_KEY"
    provider_timeout_s: int = 120

    def __post_init__(self) -> None:
        try:
            from grass_agent.manual_context import canonical_doc_sections

            self.doc_sections = canonical_doc_sections(
                self.doc_sections, strict=True
            )
        except (TypeError, ValueError):
            pass

    @classmethod
    def from_env(cls) -> "GenerationConfig":
        return cls(
            model=os.environ.get("GRASS_OLLAMA_MODEL", "qwen2.5-coder:7b"),
            embedding_model=os.environ.get("GRASS_OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            ollama_base_url=os.environ.get("GRASS_OLLAMA_BASE_URL", "http://localhost:11434"),
            rag_db_path=os.environ.get("GRASS_RAG_DB", "data/grass_knowledge.db"),
            rag_top_k=int(os.environ.get("GRASS_RAG_TOP_K", os.environ.get("RAG_TOP_K", "5"))),
            output_dir=os.environ.get("GRASS_OUTPUT_DIR", "generated"),
            num_ctx=int(os.environ.get("GRASS_NUM_CTX", "16384")),
            doc_sections=os.environ.get("GRASS_DOC_SECTIONS", "all"),
            max_tool_calls=int(os.environ.get("GRASS_MAX_TOOL_CALLS", "6")),
            tool_timeout_s=int(os.environ.get("GRASS_TOOL_TIMEOUT", "15")),
            provider=os.environ.get("GRASS_PROVIDER", "ollama"),
            base_url=(
                os.environ.get("GRASS_BASE_URL")
                or os.environ.get("GRASS_OPENAI_BASE_URL")
                or None
            ),
            api_key_env=os.environ.get("GRASS_API_KEY_ENV", "OPENCODE_API_KEY"),
            provider_timeout_s=int(os.environ.get("GRASS_PROVIDER_TIMEOUT", "120")),
        )

    def resolve_manual_budget(self) -> int:
        """Documentation budget in tokens (45% of the context by default)."""
        if self.manual_context_tokens is not None:
            return self.manual_context_tokens
        return int(0.45 * self.num_ctx)

    def effective_strict_options(self) -> bool:
        """Strict closed-enum validation is mandatory in the active modes."""
        if self.pipeline in (
            "no-rag",
            "manual-kb",
            "planned",
            "autonomous",
            "seeded-autonomous",
        ):
            return True
        return bool(self.strict_options)
