"""Tests for Langflow custom component input/output declarations.

These tests verify that every Clinical RAG Langflow custom component declares
proper visual-editor inputs and outputs.  Currently they are EXPECTED TO FAIL
for most components because they inherit empty ``inputs=[]`` and generic
``outputs=[Output(method="run")]`` from ``ThinComponent`` instead of declaring
component-specific I/O.

Run with::

    pytest tests/test_langflow_component_io_declarations.py -v
"""

from __future__ import annotations

from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Import every component, falling back gracefully when Langflow/LLM deps are
# not installed in the test environment.
# ---------------------------------------------------------------------------

from langflow.custom_components.clinical_rag.ingestion.abnormal_detector import (  # noqa: E402
    AbnormalLabDetector,
)
from langflow.custom_components.clinical_rag.ingestion.chunk_builder import (  # noqa: E402
    ClinicalChunkBuilder,
)
from langflow.custom_components.clinical_rag.ingestion.embedder import BgeM3Embedder  # noqa: E402
from langflow.custom_components.clinical_rag.memory.fact_memory import (  # noqa: E402
    FactExtractor,
)
from langflow.custom_components.clinical_rag.memory.fact_upserter import (  # noqa: E402
    FactNodeUpserter,
)
from langflow.custom_components.clinical_rag.generation.generation import (  # noqa: E402
    AnswerSynthesizer,
    HyDEGenerator,
)
from langflow.custom_components.clinical_rag.query.reranker import (  # noqa: E402
    ClinicalReranker,
    PromptSelector,
)
from langflow.custom_components.clinical_rag.ingestion.ingestion_parser import (  # noqa: E402
    ClinicalJsonParser,
)
from langflow.custom_components.clinical_rag.ingestion.neo4j_graph import (  # noqa: E402
    Neo4jClinicalGraphUpserter,
)
from langflow.custom_components.clinical_rag.ingestion.normalizer import (  # noqa: E402
    ClinicalNormalizer,
)
from langflow.custom_components.clinical_rag.ingestion.qdrant_upserter import (  # noqa: E402
    QdrantClinicalChunksUpserter,
)
from langflow.custom_components.clinical_rag.query.query_router import (  # noqa: E402
    ClinicalQueryRouter,
)
from langflow.custom_components.clinical_rag.query.retrievers import (  # noqa: E402
    Neo4jClinicalRetriever,
    PatientResolver,
    QdrantHybridRetriever,
)
from langflow.custom_components.clinical_rag.memory.retrievers import (  # noqa: E402
    FactMemoryRetriever,
)
from langflow.custom_components.clinical_rag.ingestion.storage import (  # noqa: E402
    PostgresChunkFetcher,
    PostgresClinicalUpserter,
    PostgresRawFileWriter,
)

try:
    from langflow.custom_components.clinical_rag.generation.llm import (  # noqa: E402
        OpenAICompatibleChatModelComponent,
    )

    _HAS_LLM_DEPS = True
except Exception:
    _HAS_LLM_DEPS = False

# ---------------------------------------------------------------------------
# Every ThinComponent subclass that must declare concrete I/O.
# ---------------------------------------------------------------------------

# (component_class, source_module, expected_category_prefix)
THIN_COMPONENTS: list[tuple[type, str, str]] = [
    # --- Ingestion ---
    (ClinicalJsonParser, "ingestion_parser", "Clinical RAG / Ingestion"),
    (PostgresRawFileWriter, "storage", "Clinical RAG / Ingestion"),
    (ClinicalNormalizer, "normalizer", "Clinical RAG / Ingestion"),
    (AbnormalLabDetector, "abnormal_detector", "Clinical RAG / Ingestion"),
    (PostgresClinicalUpserter, "storage", "Clinical RAG / Ingestion"),
    (Neo4jClinicalGraphUpserter, "neo4j_graph", "Clinical RAG / Ingestion"),
    (ClinicalChunkBuilder, "chunk_builder", "Clinical RAG / Ingestion"),
    (QdrantClinicalChunksUpserter, "qdrant_upserter", "Clinical RAG / Ingestion"),
    # --- Embedding ---
    (BgeM3Embedder, "embedder", "Clinical RAG / Embedding"),
    # --- Query ---
    (PatientResolver, "retrievers", "Clinical RAG / Query"),
    (ClinicalQueryRouter, "query_router", "Clinical RAG / Query"),
    (Neo4jClinicalRetriever, "retrievers", "Clinical RAG / Query"),
    (QdrantHybridRetriever, "retrievers", "Clinical RAG / Query"),
    (PostgresChunkFetcher, "storage", "Clinical RAG / Query"),
    (ClinicalReranker, "generation", "Clinical RAG / Query"),
    (PromptSelector, "generation", "Clinical RAG / Query"),
    # --- Memory ---
    (FactMemoryRetriever, "retrievers", "Clinical RAG / Memory"),
    (FactExtractor, "fact_memory", "Clinical RAG / Memory"),
    (FactNodeUpserter, "fact_upserter", "Clinical RAG / Memory"),
    # --- Generation ---
    (HyDEGenerator, "generation", "Clinical RAG / Generation"),
    (AnswerSynthesizer, "generation", "Clinical RAG / Generation"),
]

NON_THIN_COMPONENTS: list[tuple[type, str, str]] = []
if _HAS_LLM_DEPS:
    NON_THIN_COMPONENTS.append(
        (OpenAICompatibleChatModelComponent, "llm", "Clinical RAG / LLM")
    )


# --- Helper: find the output method attribute ---------------------------------


def _output_method_names(outputs: list[Any]) -> list[str]:
    """Return the list of ``method`` attribute values from *outputs*."""
    names: list[str] = []
    for out in outputs:
        method = getattr(out, "method", None)
        if method is not None:
            names.append(method)
    return names


def _input_names(inputs: list[Any]) -> list[str]:
    """Return the list of ``name`` attribute values from *inputs*."""
    return [getattr(inp, "name", "") or "" for inp in inputs]


# --- Metadata tests ----------------------------------------------------------


@pytest.mark.parametrize("component_cls,module,category_prefix", THIN_COMPONENTS)
def test_thin_component_metadata_exists(
    component_cls: type, module: str, category_prefix: str
) -> None:
    """Every component must have ``display_name``, ``name``, ``description``,
    ``icon``, and ``category``."""
    inst = component_cls()
    assert inst.display_name, f"{component_cls.__name__} missing display_name"
    assert inst.name, f"{component_cls.__name__} missing name"
    assert inst.description, f"{component_cls.__name__} missing description"
    assert inst.icon, f"{component_cls.__name__} missing icon"
    assert inst.category, f"{component_cls.__name__} missing category"


@pytest.mark.parametrize("component_cls,module,category_prefix", NON_THIN_COMPONENTS)
def test_non_thin_component_metadata_exists(
    component_cls: type, module: str, category_prefix: str
) -> None:
    inst = component_cls()
    assert inst.display_name, f"{component_cls.__name__} missing display_name"
    assert inst.name, f"{component_cls.__name__} missing name"
    assert inst.description, f"{component_cls.__name__} missing description"
    assert inst.icon, f"{component_cls.__name__} missing icon"
    # category may not exist on all non-ThinComponent bases
    if hasattr(inst, "category"):
        assert inst.category, f"{component_cls.__name__} missing category"


# --- Input declarations (expected to FAIL for ThinComponent subclasses) -------


@pytest.mark.parametrize("component_cls,module,category_prefix", THIN_COMPONENTS)
def test_thin_component_inputs_are_declared(
    component_cls: type, module: str, category_prefix: str
) -> None:
    """Every component must declare at least one visual-editor input.

    Currently all ThinComponent subclasses inherit ``inputs=[]`` from the
    base class, so this test is expected to **fail for every component**.
    """
    inst = component_cls()
    assert len(inst.inputs) > 0, (
        f"{component_cls.__name__} declares zero inputs. "
        f"Define component-specific ``inputs`` (e.g. StrInput, IntInput, …) "
        f"matching ``langflow/component_io_contracts.yaml``."
    )


@pytest.mark.parametrize("component_cls,module,category_prefix", NON_THIN_COMPONENTS)
def test_non_thin_component_inputs_are_declared(
    component_cls: type, module: str, category_prefix: str
) -> None:
    inst = component_cls()
    assert len(inst.inputs) > 0, f"{component_cls.__name__} declares zero inputs. "


# --- Output declarations -----------------------------------------------------


@pytest.mark.parametrize("component_cls,module,category_prefix", THIN_COMPONENTS)
def test_thin_component_outputs_are_declared(
    component_cls: type, module: str, category_prefix: str
) -> None:
    """Every component must declare at least one output, and each output's
    ``method`` name must resolve to a real method on the component class.

    Currently all ThinComponent subclasses inherit the generic
    ``outputs=[Output(method="run")]``.  While the method *does* exist, the
    outputs are not component-specific — components that return multiple named
    values should declare multiple outputs.
    """
    inst = component_cls()
    assert len(inst.outputs) > 0, f"{component_cls.__name__} declares zero outputs"

    for out in inst.outputs:
        method_name = getattr(out, "method", None)
        assert method_name is not None, (
            f"{component_cls.__name__} output {out!r} has no ``method``"
        )
        assert hasattr(inst, method_name), (
            f"{component_cls.__name__} output method ``{method_name}`` "
            f"is not defined on the class"
        )


@pytest.mark.parametrize("component_cls,module,category_prefix", NON_THIN_COMPONENTS)
def test_non_thin_component_outputs_are_declared(
    component_cls: type, module: str, category_prefix: str
) -> None:
    inst = component_cls()
    assert len(inst.outputs) > 0, f"{component_cls.__name__} declares zero outputs"
    for out in inst.outputs:
        method_name = getattr(out, "method", None)
        if method_name is not None:
            assert hasattr(inst, method_name), (
                f"{component_cls.__name__} output method ``{method_name}`` "
                f"not defined on class"
            )


# --- Forbidden raw client-object names in visual-editor inputs ----------------


# Names that should never appear as visual-editor input names because they
# correspond to internal Python client objects wired outside the visual editor.
_FORBIDDEN_INPUT_NAMES = {
    "repository",
    "qdrant_client",
    "neo4j_client",
    "llm_client",
    "reranker_llm",
}


@pytest.mark.parametrize("component_cls,module,category_prefix", THIN_COMPONENTS)
def test_thin_component_inputs_avoid_raw_client_names(
    component_cls: type, module: str, category_prefix: str
) -> None:
    """Visual-editor input names must not expose raw Python client objects.

    Names like ``repository``, ``qdrant_client``, ``llm_client``, and
    ``reranker_llm`` are internal wiring — they must **not** appear as
    declared ``inputs`` on the component.
    """
    inst = component_cls()
    names = _input_names(inst.inputs)
    for forbidden in _FORBIDDEN_INPUT_NAMES:
        assert forbidden not in names, (
            f"{component_cls.__name__} input name '{forbidden}' is a raw "
            f"Python client object name; use a business-level input instead."
        )


@pytest.mark.parametrize("component_cls,module,category_prefix", NON_THIN_COMPONENTS)
def test_non_thin_component_inputs_avoid_raw_client_names(
    component_cls: type, module: str, category_prefix: str
) -> None:
    inst = component_cls()
    names = _input_names(inst.inputs)
    for forbidden in _FORBIDDEN_INPUT_NAMES:
        assert forbidden not in names, (
            f"{component_cls.__name__} input name '{forbidden}' is a raw "
            f"Python client object name."
        )


# --- Component-specific input/output contracts (from YAML) --------------------
#
# These tests verify that the *contract* from component_io_contracts.yaml
# matches what each component actually declares.
# -----------------------------------------------------------------------------


def _load_contract_io(component_name: str) -> tuple[set[str], set[str]]:
    """Read the expected input/output field names from the YAML contract."""
    from pathlib import Path

    import yaml

    contracts_path = (
        Path(__file__).resolve().parents[1] / "langflow" / "component_io_contracts.yaml"
    )
    with contracts_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    comp = data.get("components", {}).get(component_name, {})
    expected_inputs: set[str] = set(comp.get("input", {}).keys())
    expected_outputs: set[str] = set(comp.get("output", {}).keys())
    return expected_inputs, expected_outputs


# Map contract component names to their classes and expected I/O field sets.
# Each entry:  (component_cls, contract_name, expected_input_names, expected_output_names)
_CONTRACT_COMPONENTS: list[tuple[type, str, tuple[str, ...], tuple[str, ...]]] = []

try:
    import yaml  # noqa: F811

    _HAVE_YAML = True
except ImportError:
    _HAVE_YAML = False

if _HAVE_YAML:
    # Pre-resolve all contract entries so parametrization can inspect them.
    _cls_by_contract_name: dict[str, type] = {
        "ClinicalJsonParser": ClinicalJsonParser,
        "PostgresRawFileWriter": PostgresRawFileWriter,
        "ClinicalNormalizer": ClinicalNormalizer,
        "AbnormalLabDetector": AbnormalLabDetector,
        "PostgresClinicalUpserter": PostgresClinicalUpserter,
        "Neo4jClinicalGraphUpserter": Neo4jClinicalGraphUpserter,
        "ClinicalChunkBuilder": ClinicalChunkBuilder,
        "BgeM3Embedder": BgeM3Embedder,
        "QdrantClinicalChunksUpserter": QdrantClinicalChunksUpserter,
        "PatientResolver": PatientResolver,
        "ClinicalQueryRouter": ClinicalQueryRouter,
        "Neo4jClinicalRetriever": Neo4jClinicalRetriever,
        "QdrantHybridRetriever": QdrantHybridRetriever,
        "PostgresChunkFetcher": PostgresChunkFetcher,
        "ClinicalReranker": ClinicalReranker,
        "PromptSelector": PromptSelector,
        "AnswerSynthesizer": AnswerSynthesizer,
        "FactMemoryRetriever": FactMemoryRetriever,
        "FactExtractor": FactExtractor,
        "FactNodeUpserter": FactNodeUpserter,
        "HyDEGenerator": HyDEGenerator,
    }

    for _name, _cls in _cls_by_contract_name.items():
        _exp_in, _exp_out = _load_contract_io(_name)
        _CONTRACT_COMPONENTS.append(
            (_cls, _name, tuple(sorted(_exp_in)), tuple(sorted(_exp_out)))
        )


@pytest.mark.skipif(not _HAVE_YAML, reason="PyYAML not installed")
@pytest.mark.parametrize(
    "component_cls,contract_name,expected_input_fields,expected_output_fields",
    _CONTRACT_COMPONENTS,
)
def test_component_inputs_match_contract(
    component_cls: type,
    contract_name: str,
    expected_input_fields: tuple[str, ...],
    expected_output_fields: tuple[str, ...],
) -> None:
    """Component's declared input names should match the contract YAML.

    This test checks that the *component* declares the inputs the contract
    says it should.  Since currently all inputs are empty this will report
    the full gap for every component.
    """
    inst = component_cls()
    actual_names = {getattr(inp, "name", "") for inp in inst.inputs}

    missing = set(expected_input_fields) - actual_names
    extra = actual_names - set(expected_input_fields)

    if missing or extra:
        msg_parts = [f"\n{contract_name} input mismatch:"]
        if missing:
            msg_parts.append(f"  Missing from component: {sorted(missing)}")
        if extra:
            msg_parts.append(f"  Unexpected on component: {sorted(extra)}")
        msg_parts.append(f"  Expected: {sorted(expected_input_fields)}")
        msg_parts.append(f"  Actual:   {sorted(actual_names)}")
        pytest.fail("\n".join(msg_parts), pytrace=False)
