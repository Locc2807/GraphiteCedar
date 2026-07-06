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


def test_build_template_lab_review():
    """build_template() returns Message with lab_review intent template text."""
    from query_components.prompt_builder import PromptBuilderComponent

    comp = PromptBuilderComponent.__new__(PromptBuilderComponent)
    comp.analysis = _make_analysis_data(intent_classification="lab_review")
    comp.fused_context = _make_fused_context()

    msg = comp.build_template()

    assert isinstance(msg, Message)
    assert "xét nghiệm" in msg.text
    assert "ALT 23.34 U/l" in msg.text
    assert "Bằng chứng lâm sàng" in msg.text


def test_build_template_general():
    """build_template() returns Message with general intent template."""
    from query_components.prompt_builder import PromptBuilderComponent

    comp = PromptBuilderComponent.__new__(PromptBuilderComponent)
    comp.analysis = _make_analysis_data(intent_classification="general")
    comp.fused_context = _make_fused_context()

    msg = comp.build_template()

    assert isinstance(msg, Message)
    assert "trợ lý" in msg.text


def test_build_user_context_output():
    """build_user_context_output() returns Message with user intent and clinical data."""
    from query_components.prompt_builder import PromptBuilderComponent

    comp = PromptBuilderComponent.__new__(PromptBuilderComponent)
    comp.analysis = _make_analysis_data(user_intent="Xét nghiệm gan?")
    comp.fused_context = _make_fused_context()

    msg = comp.build_user_context_output()

    assert isinstance(msg, Message)
    assert "Xét nghiệm gan?" in msg.text
    assert "ALT 23.34 U/l" in msg.text
    assert "DR180001474" in msg.text


def test_build_user_context_output_empty_context():
    """build_user_context_output() handles empty context gracefully."""
    from query_components.prompt_builder import PromptBuilderComponent

    comp = PromptBuilderComponent.__new__(PromptBuilderComponent)
    comp.analysis = _make_analysis_data(user_intent="Kiểm tra", patient_scope=None)
    comp.fused_context = Data(data={"clinical_context": [], "structured_data": [], "memory_context": []})

    msg = comp.build_user_context_output()

    assert isinstance(msg, Message)
    assert "không có dữ liệu" in msg.text