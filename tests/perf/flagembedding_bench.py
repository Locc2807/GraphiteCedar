"""BGE-M3 local profiling harness. Run with: BENCH=1 pytest -s -m slow"""

import functools
import json
import os
import platform
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

import pytest

pytestmark = pytest.mark.slow

_bench_enabled = os.environ.get("BENCH", "0") == "1"

try:
    from FlagEmbedding import BGEM3FlagModel

    _has_bge = True
except ImportError:
    _has_bge = False

# Evidence accumulator
_EVIDENCE: Dict[str, Any] = {"metadata": {}, "scenarios": []}


@pytest.fixture(autouse=True, scope="session")
def _gather_metadata():
    """Collect system and dependency metadata."""
    _EVIDENCE["metadata"] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "torch_version": "",
        "flagembedding_version": "",
    }
    try:
        import torch

        _EVIDENCE["metadata"]["cuda_available"] = torch.cuda.is_available()
        _EVIDENCE["metadata"]["torch_version"] = torch.__version__
    except ImportError:
        pass
    try:
        import FlagEmbedding

        _EVIDENCE["metadata"]["flagembedding_version"] = getattr(
            FlagEmbedding, "__version__", "unknown"
        )
    except ImportError:
        pass


def _record_scenario(name: str, data: dict):
    """Record test scenario results."""
    data["scenario_name"] = name
    data["timestamp"] = datetime.utcnow().isoformat()
    _EVIDENCE["scenarios"].append(data)


@pytest.fixture(autouse=True, scope="session")
def _write_evidence(request):
    """Write accumulated evidence to JSON file at session end."""
    yield
    evidence_dir = os.path.join(os.getcwd(), ".omo", "evidence")
    os.makedirs(evidence_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(evidence_dir, f"perf-bge-m3-{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_EVIDENCE, f, indent=2, ensure_ascii=False)
    print(f"\n[Evidence] Wrote {path}")


@functools.cache
def _get_cached_model() -> Any:
    """Return cached model instance for warm tests."""
    if not _has_bge:
        return None
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
    # Warmup encode
    model.encode(["warmup"], return_dense=True, return_sparse=True)
    return model


def _percentile(values: List[float], p: int) -> float:
    """Calculate percentile."""
    sorted_values = sorted(values)
    idx = int(len(sorted_values) * p / 100)
    return sorted_values[min(idx, len(sorted_values) - 1)]


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_cold_load():
    """Time cold model instantiation."""
    start = time.perf_counter()
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
    cold_load_seconds = time.perf_counter() - start

    # Check HF cache size if exists
    cache_size_mb = 0
    try:
        from transformers import TRANSFORMERS_CACHE

        if os.path.exists(TRANSFORMERS_CACHE):
            total_size = sum(
                os.path.getsize(os.path.join(dirpath, filename))
                for dirpath, _, filenames in os.walk(TRANSFORMERS_CACHE)
                for filename in filenames
            )
            cache_size_mb = total_size / (1024 * 1024)
    except Exception:
        pass

    _record_scenario(
        "cold_load",
        {
            "cold_load_seconds": cold_load_seconds,
            "cache_size_mb": cache_size_mb,
        },
    )
    print(
        f"\n[cold_load] {cold_load_seconds:.3f}s, cache: {cache_size_mb:.1f} MB"
    )


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_warm_encode_single():
    """Warm encode single query with dense and sparse vectors."""
    model = _get_cached_model()
    query = ["sample query"]
    timings = []

    for _ in range(10):
        start = time.perf_counter()
        model.encode(query, return_dense=True, return_sparse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings.append(elapsed_ms)

    mean_ms = sum(timings) / len(timings)
    p50_ms = _percentile(timings, 50)
    p95_ms = _percentile(timings, 95)

    _record_scenario(
        "warm_encode_single",
        {"mean_ms": mean_ms, "p50_ms": p50_ms, "p95_ms": p95_ms, "iterations": 10},
    )
    print(
        f"\n[warm_encode_single] mean: {mean_ms:.2f}ms, p50: {p50_ms:.2f}ms, p95: {p95_ms:.2f}ms"
    )


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_warm_encode_sparse_only():
    """Warm encode with sparse vectors only."""
    model = _get_cached_model()
    query = ["sample query"]
    timings = []

    for _ in range(10):
        start = time.perf_counter()
        model.encode(query, return_dense=False, return_sparse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings.append(elapsed_ms)

    mean_ms = sum(timings) / len(timings)
    p50_ms = _percentile(timings, 50)
    p95_ms = _percentile(timings, 95)

    _record_scenario(
        "warm_encode_sparse_only",
        {"mean_ms": mean_ms, "p50_ms": p50_ms, "p95_ms": p95_ms, "iterations": 10},
    )
    print(
        f"\n[warm_encode_sparse_only] mean: {mean_ms:.2f}ms, p50: {p50_ms:.2f}ms, p95: {p95_ms:.2f}ms"
    )


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_warm_encode_dense_only():
    """Warm encode with dense vectors only."""
    model = _get_cached_model()
    query = ["sample query"]
    timings = []

    for _ in range(10):
        start = time.perf_counter()
        model.encode(query, return_dense=True, return_sparse=False)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings.append(elapsed_ms)

    mean_ms = sum(timings) / len(timings)
    p50_ms = _percentile(timings, 50)
    p95_ms = _percentile(timings, 95)

    _record_scenario(
        "warm_encode_dense_only",
        {"mean_ms": mean_ms, "p50_ms": p50_ms, "p95_ms": p95_ms, "iterations": 10},
    )
    print(
        f"\n[warm_encode_dense_only] mean: {mean_ms:.2f}ms, p50: {p50_ms:.2f}ms, p95: {p95_ms:.2f}ms"
    )


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_batch_throughput():
    """Encode batches of varying sizes and report ms/query."""
    model = _get_cached_model()
    batch_sizes = [1, 8, 32, 64]
    results = {}

    for batch_size in batch_sizes:
        queries = [f"query {i}" for i in range(batch_size)]
        start = time.perf_counter()
        model.encode(queries, return_dense=True, return_sparse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000
        ms_per_query = elapsed_ms / batch_size
        results[f"batch_{batch_size}"] = {
            "total_ms": elapsed_ms,
            "ms_per_query": ms_per_query,
        }
        print(
            f"\n[batch_throughput] batch_size={batch_size}: {ms_per_query:.2f} ms/query"
        )

    _record_scenario("batch_throughput", results)


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_max_length_sweep():
    """Encode long Vietnamese clinical paragraph at various max_length settings."""
    model = _get_cached_model()

    # Synthetic Vietnamese clinical paragraph (~2000 chars)
    paragraph = (
        "Bệnh nhân nam 45 tuổi nhập viện với triệu chứng đau ngực lan ra cánh tay trái, "
        "khó thở và ra mồ hôi lạnh kéo dài 2 giờ. Tiền sử bệnh tật bao gồm tăng huyết áp, "
        "đái tháo đường type 2 và hút thuốc lá 20 năm. Khám lâm sàng: huyết áp 160/95 mmHg, "
        "mạch 110 lần/phút, nhịp thở 22 lần/phút, SpO2 94% không khí phòng. Điện tâm đồ "
        "cho thấy ST chênh lên ở các chuyển đạo V2-V4, gợi ý nhồi máu cơ tim thành trước. "
        "Xét nghiệm máu: Troponin-I tăng cao (0.8 ng/mL), CK-MB tăng, glucose máu 280 mg/dL, "
        "HbA1c 8.2%, creatinine 1.5 mg/dL. Siêu âm tim cho thấy giảm động vùng thành trước "
        "thất trái, phân suất tống máu (EF) 40%. Chẩn đoán xác định: Nhồi máu cơ tim cấp "
        "ST chênh lên (STEMI) thành trước, suy tim độ II theo NYHA. Điều trị khẩn cấp bao gồm "
        "can thiệp mạch vành qua da (PCI) với đặt stent động mạch liên thất trước (LAD), "
        "thuốc chống đông tập (aspirin, clopidogrel), thuốc ức chế men chuyển (ACE inhibitor), "
        "beta-blocker, statin liều cao và insulin để kiểm soát đường huyết. Sau thủ thuật, "
        "bệnh nhân được chuyển ICU theo dõi, tình trạng ổn định dần, không có biến chứng "
        "chảy máu hoặc rối loạn nhịp tim nghiêm trọng. Kế hoạch xuất viện bao gồm phục hồi "
        "chức năng tim mạch, điều chỉnh yếu tố nguy cơ (kiểm soát huyết áp, đường huyết, "
        "cai thuốc lá) và theo dõi định kỳ tại phòng khám tim mạch. "
        * 2  # repeat to reach ~2000 chars
    )

    max_lengths = [128, 256, 512, 1024]
    results = {}

    for max_len in max_lengths:
        start = time.perf_counter()
        model.encode([paragraph], return_dense=True, return_sparse=True, max_length=max_len)
        elapsed_ms = (time.perf_counter() - start) * 1000
        results[f"max_length_{max_len}"] = elapsed_ms
        print(f"\n[max_length_sweep] max_length={max_len}: {elapsed_ms:.2f}ms")

    _record_scenario("max_length_sweep", results)


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_device_sweep():
    """Test encoding on CPU and CUDA if available."""
    results = {}

    # CPU test
    start = time.perf_counter()
    model_cpu = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False, device="cpu")
    model_cpu.encode(["warmup"], return_dense=True, return_sparse=True)
    model_cpu.encode(["sample query"], return_dense=True, return_sparse=True)
    cpu_ms = (time.perf_counter() - start) * 1000
    results["cpu_ms"] = cpu_ms
    print(f"\n[device_sweep] CPU: {cpu_ms:.2f}ms")

    # CUDA test if available
    try:
        import torch

        if torch.cuda.is_available():
            start = time.perf_counter()
            model_cuda = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, device="cuda")
            model_cuda.encode(["warmup"], return_dense=True, return_sparse=True)
            model_cuda.encode(["sample query"], return_dense=True, return_sparse=True)
            cuda_ms = (time.perf_counter() - start) * 1000
            results["cuda_ms"] = cuda_ms
            print(f"\n[device_sweep] CUDA: {cuda_ms:.2f}ms")
        else:
            results["cuda_ms"] = None
            print("\n[device_sweep] CUDA not available")
    except ImportError:
        results["cuda_ms"] = None
        print("\n[device_sweep] torch not available for CUDA test")

    _record_scenario("device_sweep", results)


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_cumulative_50():
    """Run 50 sequential queries and report statistics."""
    model = _get_cached_model()
    timings = []

    for i in range(50):
        query = [f"clinical query {i}"]
        start = time.perf_counter()
        model.encode(query, return_dense=True, return_sparse=True, max_length=512)
        elapsed_ms = (time.perf_counter() - start) * 1000
        timings.append(elapsed_ms)

    mean_ms = sum(timings) / len(timings)
    p50_ms = _percentile(timings, 50)
    p95_ms = _percentile(timings, 95)
    std_ms = (sum((x - mean_ms) ** 2 for x in timings) / len(timings)) ** 0.5

    _record_scenario(
        "cumulative_50",
        {
            "mean_ms": mean_ms,
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "std_ms": std_ms,
            "iterations": 50,
        },
    )
    print(
        f"\n[cumulative_50] mean: {mean_ms:.2f}ms, p50: {p50_ms:.2f}ms, "
        f"p95: {p95_ms:.2f}ms, std: {std_ms:.2f}ms"
    )


@pytest.mark.skipif(
    not _bench_enabled or not _has_bge,
    reason="BENCH not set or FlagEmbedding not installed",
)
def test_qdrant_network_cost():
    """Compare new-client-per-call vs cached-client latency for Qdrant queries."""
    if os.environ.get("BENCH_QDRANT", "0") != "1":
        pytest.skip("BENCH_QDRANT not set")

    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue
    except ImportError:
        pytest.skip("qdrant-client not installed")

    qdrant_url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    collection_name = "clinical_chunks"

    # New client per call
    new_client_timings = []
    for _ in range(5):
        start = time.perf_counter()
        client = QdrantClient(url=qdrant_url)
        try:
            client.query_points(
                collection_name=collection_name,
                query=[0.1] * 1024,
                limit=10,
                query_filter=Filter(
                    must=[
                        FieldCondition(
                            key="patient_ref_code", match=MatchValue(value="PAT-001")
                        )
                    ]
                ),
            )
        except Exception:
            pass  # Collection may not exist in test env
        elapsed_ms = (time.perf_counter() - start) * 1000
        new_client_timings.append(elapsed_ms)

    # Cached client
    cached_client = QdrantClient(url=qdrant_url)
    cached_client_timings = []
    for _ in range(5):
        start = time.perf_counter()
        try:
            cached_client.query_points(
                collection_name=collection_name,
                query=[0.1] * 1024,
                limit=10,
                query_filter=Filter(
                    must=[
                        FieldCondition(
                            key="patient_ref_code", match=MatchValue(value="PAT-001")
                        )
                    ]
                ),
            )
        except Exception:
            pass
        elapsed_ms = (time.perf_counter() - start) * 1000
        cached_client_timings.append(elapsed_ms)

    new_mean = sum(new_client_timings) / len(new_client_timings)
    cached_mean = sum(cached_client_timings) / len(cached_client_timings)

    _record_scenario(
        "qdrant_network_cost",
        {
            "new_client_mean_ms": new_mean,
            "cached_client_mean_ms": cached_mean,
            "overhead_ms": new_mean - cached_mean,
        },
    )
    print(
        f"\n[qdrant_network_cost] new_client: {new_mean:.2f}ms, "
        f"cached: {cached_mean:.2f}ms, overhead: {new_mean - cached_mean:.2f}ms"
    )
