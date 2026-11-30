"""Pure zero-documentation baseline: no retrieval, cards, or tool context."""

from __future__ import annotations

from config import GenerationConfig
from code_generator import GrassCodeGenerator
from grass_agent.config import ExecutionConfig
from grass_agent.healing import Healer, RepairTurn


class _Provider:
    def __init__(self):
        self.messages = None
        self.last_stats = {"prompt_tokens": 4, "completion_tokens": 6}

    def generate_embeddings(self, text):
        raise AssertionError("no-rag must not request embeddings")

    def chat(self, messages, options=None):
        self.messages = messages
        return "from grass.tools import Tools\ntools = Tools()\n"


class _Retriever:
    def __init__(self):
        self.retrieved = False
        self.manual = False

    def retrieve(self, *args, **kwargs):
        self.retrieved = True
        raise AssertionError("no-rag must not retrieve documentation")

    def get_manual(self, name):
        self.manual = True
        raise AssertionError("no-rag must not render manual cards")

    def get_tool(self, name):
        return None


def _generator():
    provider = _Provider()
    retriever = _Retriever()
    generator = GrassCodeGenerator(
        GenerationConfig(pipeline="no-rag"), provider, retriever
    )
    return generator, provider, retriever


def test_no_rag_is_a_valid_active_pipeline():
    config = ExecutionConfig(pipeline="no-rag")
    assert config.config_errors() == []
    assert config.effective_strict_options() is True


def test_system_prompt_uses_a_scoped_region_rule():
    from code_generator import SYSTEM_PROMPT

    assert "Do not permanently alter the user's computational region" in SYSTEM_PROMPT
    assert "grass.script.RegionManager()" in SYSTEM_PROMPT
    assert "with grass.script.use_temp_region():" in SYSTEM_PROMPT
    assert "use_temp_region()" in SYSTEM_PROMPT
    assert "Do not change the computational region." not in SYSTEM_PROMPT


def test_no_rag_attempt_one_bypasses_retrieval_and_cards():
    generator, provider, retriever = _generator()
    result = generator.generate_result(
        "Buffer the streams by 100 meters.",
        inventory_block="### Available Dataset Maps\nAvailable Vectors: [streams]",
    )

    assert result.code.startswith("from grass.tools import Tools")
    assert result.manual_cards == []
    assert result.manual_tokens == 0
    assert retriever.retrieved is False
    assert retriever.manual is False
    user_message = provider.messages[1]["content"]
    assert "Task: Buffer the streams by 100 meters." in user_message
    assert "### Available Dataset Maps" in user_message
    assert "manual cards" not in user_message.lower()
    assert "documentation" not in user_message.lower()


def test_no_rag_repair_context_contains_only_script_and_raw_error():
    generator, provider, retriever = _generator()
    healer = Healer(
        generator.config,
        provider,
        retriever,
        pipeline="no-rag",
    )
    context = healer.build_context(
        original_prompt="Buffer the streams by 100 meters.",
        previous_code="tools.v_buffer(input='streams', output='x', distance=100)\n",
        error_text="ERROR: Raster map <streams> not found",
        failing_tool="v.buffer",
        history=[RepairTurn(ordinal=1, error_excerpt="old error")],
    )

    assert context.no_rag is True
    assert context.tool_documentation == ""
    assert context.available_maps == ""
    assert context.attempt_history == []
    assert context.manual_card == ""
    message = context.to_user_message()
    assert context.previous_code in message
    assert context.error_text in message
    assert "Task:" not in message
    assert "Manual card" not in message
    assert "Available Dataset Maps" not in message
    assert retriever.retrieved is False
    assert retriever.manual is False
