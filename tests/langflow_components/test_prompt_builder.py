"""Tests for PromptBuilderComponent."""
from __future__ import annotations

from lfx.schema import Data, Message


def _make_analysis_data(**overrides):
    payload = {
        "user_intent": "Xét nghiệm gan",
        "patient_scope": "DR180001474",
        "rewritten_query": "",
        "hyde_document": "",
        "retrieval_plan": {"sql": True, "vector": True, "graph": True},
        "intent_classification": "lab_review",
        "confidence": 0.9,
    }
    payload.update(overrides)
    return Data(data=payload)


def _make_fused_context(**overrides):
    """Return a Message with fused context text, as ContextFusion now emits."""
    base_parts = [
        "ALT 23.34 U/l",
        "AST 18.36 U/l",
        "{'source': 'sql', 'chunk_ref_code': 'CHK001', 'metadata': {}}",
        "allergy: Penicillin",
    ]
    text = "\n".join(str(p) for p in base_parts)
    payload = {"text": text}
    payload.update(overrides)
    return Message(text=payload["text"])


def _init_inputs(comp, **kwargs):
    """Initialize lfx component inputs for __new__-based testing."""
    comp._attributes = dict(kwargs)
    comp._inputs = {
        k: type("obj", (object,), {"value": v})() for k, v in kwargs.items()
    }


def test_build_template_lab_review():
    """build_template() returns Message with lab_review intent template text."""
    from prompt.prompt_builder import PromptBuilderComponent

    comp = PromptBuilderComponent.__new__(PromptBuilderComponent)
    _init_inputs(comp, base_prompt="You are a medical assistant.", intent_prompts=None)
    comp.analysis = _make_analysis_data(intent_classification="lab_explanation")
    comp.fused_context = _make_fused_context()

    msg = comp.build_system_prompt()

    assert isinstance(msg, Message)
    assert "ALT 23.34 U/l" in msg.text


def test_build_template_general():
    """build_system_prompt() returns Message with general intent template."""
    from prompt.prompt_builder import PromptBuilderComponent

    comp = PromptBuilderComponent.__new__(PromptBuilderComponent)
    _init_inputs(comp, base_prompt="You are a medical assistant.", intent_prompts=None)
    comp.analysis = _make_analysis_data(intent_classification="general")
    comp.fused_context = _make_fused_context()

    msg = comp.build_system_prompt()

    assert isinstance(msg, Message)
    assert "You are a medical assistant" in msg.text


def test_build_system_prompt_with_context():
    """build_system_prompt() returns Message with fused context."""
    from prompt.prompt_builder import PromptBuilderComponent

    comp = PromptBuilderComponent.__new__(PromptBuilderComponent)
    _init_inputs(comp, base_prompt="You are a medical assistant.", intent_prompts=None)
    comp.analysis = _make_analysis_data(intent_classification="general")
    comp.fused_context = _make_fused_context()

    msg = comp.build_system_prompt()

    assert isinstance(msg, Message)
    assert "ALT 23.34 U/l" in msg.text