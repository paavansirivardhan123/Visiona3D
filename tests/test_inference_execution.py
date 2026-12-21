"""Compute selection, same-frame joins, lifecycle, and warmup state isolation."""
from copy import deepcopy
from contextlib import contextmanager
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from core.config import Intrinsics, MountConfig
from geometry.scale import ScaleEstimator
from perception.execution import InferenceExecutionConfig, SameFrameExecutor, configure_inference
from perception.fakes import FakeDepthBackend, FakeDetector, FakeSegBackend
from perception.pipeline import PerceptionPipeline


def _fake_torch(monkeypatch, *, cuda=False, count=0, mps=False, threads=8):
    state = {"threads": threads, "set_calls": []}
    def set_threads(value):
        state["threads"] = value
        state["set_calls"].append(value)
    fake = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda, device_count=lambda: count),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        get_num_threads=lambda: state["threads"], set_num_threads=set_threads,
    )
    monkeypatch.setattr("perception.execution.importlib.import_module", lambda name: fake)
    return state


@pytest.mark.parametrize("device", ["gpu", "cuda:-1", "cuda:abc", "CPU", "", None])
def test_device_syntax_rejected(device):
    with pytest.raises(ValueError, match="device must"):
        InferenceExecutionConfig(device=device)


@pytest.mark.parametrize("threads", [0, -1, True, 2.5, "4"])
def test_thread_budget_requires_integer(threads):
    with pytest.raises(ValueError, match="cpu_threads"):
        InferenceExecutionConfig(cpu_threads=threads)


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
def test_explicit_accelerator_unavailable_does_not_fallback(monkeypatch, device):
    _fake_torch(monkeypatch)
    with pytest.raises(RuntimeError, match="unavailable"):
        configure_inference(InferenceExecutionConfig(device))


@pytest.mark.parametrize("cuda,count,mps,expected", [
    (False, 0, False, "cpu"), (False, 0, True, "mps"), (True, 2, True, "cuda:0")])
def test_auto_resolution_and_thread_cap(monkeypatch, cuda, count, mps, expected):
    state = _fake_torch(monkeypatch, cuda=cuda, count=count, mps=mps)
    first = configure_inference(InferenceExecutionConfig("auto", 2))
    assert first["resolved_device"] == expected
    assert first["cpu_threads"] == 2
    configure_inference(InferenceExecutionConfig("auto", 2))
    assert state["set_calls"] == [2]


def test_cuda_index_checked(monkeypatch):
    _fake_torch(monkeypatch, cuda=True, count=1)
    with pytest.raises(RuntimeError, match="unavailable"):
        configure_inference(InferenceExecutionConfig("cuda:1"))


def test_parallel_calls_overlap_on_one_owned_immutable_snapshot():
    barrier = threading.Barrier(3)
    images = []
    class Backend:
        def predict(self, image):
            images.append(image)
            barrier.wait(timeout=5)
            assert not image.flags.writeable
            return []
    executor = SameFrameExecutor(parallel=True)
    image = np.zeros((8, 8, 3), np.uint8)
    try:
        results = executor.run(dict.fromkeys(executor.STAGES, Backend()), image)
        assert all(result.error is None for result in results.values())
        assert len(images) == 3
        assert all(current is images[0] for current in images)
        assert images[0] is not image
        workers = tuple(executor._threads)
        executor.run(dict.fromkeys(executor.STAGES, Backend()), image)
        assert tuple(executor._threads) == workers
        assert len(workers) == 3
        assert all(inbox.maxsize == 1 and inbox.empty() for inbox in executor._queues.values())
    finally:
        executor.close()
        for worker in executor._threads:
            worker.join(timeout=1)
    assert not any(worker.is_alive() for worker in workers)


def test_branch_exception_does_not_discard_other_results():
    class Good:
        def predict(self, image):
            return []
    class Bad:
        def predict(self, image):
            raise ValueError("broken depth")
    executor = SameFrameExecutor(parallel=True)
    try:
        result = executor.run({"seg": Good(), "depth": Bad(), "detector": Good()}, np.zeros((2, 2, 3), np.uint8))
        assert isinstance(result["depth"].error, ValueError)
        assert result["seg"].error is None
        assert result["detector"].error is None
    finally:
        executor.close()


def test_close_invalidates_blocked_frame_and_prevents_new_work():
    entered, release = threading.Event(), threading.Event()
    class Blocking:
        def predict(self, image):
            entered.set()
            release.wait(5)
            return []
    executor = SameFrameExecutor(parallel=True)
    errors = []
    def run():
        try:
            executor.run(dict.fromkeys(executor.STAGES, Blocking()), np.zeros((2, 2, 3), np.uint8))
        except RuntimeError as exc:
            errors.append(str(exc))
    caller = threading.Thread(target=run)
    caller.start()
    try:
        assert entered.wait(2)
        with pytest.raises(RuntimeError, match="in-flight"):
            executor.run({}, np.zeros((2, 2, 3), np.uint8))
        executor.close()
        caller.join(timeout=1)
        assert not caller.is_alive()
        assert errors and "closed" in errors[0]
        with pytest.raises(RuntimeError, match="closed"):
            executor.run({}, np.zeros((2, 2, 3), np.uint8))
    finally:
        release.set()
        caller.join(timeout=2)
        for worker in executor._threads:
            worker.join(timeout=1)


def _pipeline(parallel=False):
    k = Intrinsics.from_fov(160, 120, 75)
    mount = MountConfig(h_known=1.4, pitch_deg=15)
    scene = dict(K=k, H=120, W=160, h=1.4, pitch_deg=15, wall_distance=4, seed=3)
    return PerceptionPipeline(FakeSegBackend(**scene), FakeDepthBackend(**scene), FakeDetector(**scene),
                              k, mount, ScaleEstimator(mount), parallel_inference=parallel)


def test_parallel_preserves_postprocessing_and_geometry():
    image = np.zeros((120, 160, 3), np.uint8)
    serial, parallel = _pipeline(), _pipeline(True)
    try:
        first, second = serial.run(image), parallel.run(image)
        assert first.statuses == second.statuses
        np.testing.assert_array_equal(first.seg.labels, second.seg.labels)
        np.testing.assert_allclose(first.depth.depth_m, second.depth.depth_m, equal_nan=True)
        np.testing.assert_allclose(first.lift.point_map_g, second.lift.point_map_g, equal_nan=True)
        assert "inference" in second.timings
        assert all(ms >= 0 for ms in second.timings.values())
    finally:
        serial.close()
        parallel.close()


def test_warmup_restores_existing_scale_and_rng_state():
    pipeline = _pipeline(True)
    image = np.zeros((120, 160, 3), np.uint8)
    try:
        pipeline.run(image)
        scale_state = deepcopy(pipeline.estimator.__dict__)
        rng_state = deepcopy(pipeline.rng.bit_generator.state)
        report = pipeline.warmup(image, iterations=2)
        assert report["errors"] == []
        assert report["iterations"] == 2
        assert pipeline.estimator.__dict__ == scale_state
        assert pipeline.rng.bit_generator.state == rng_state
    finally:
        pipeline.close()


def test_parallel_failure_and_bad_segmentation_remain_fail_closed():
    pipeline = _pipeline(True)
    class Bad:
        def predict(self, image):
            raise RuntimeError("deliberate")
    pipeline.seg = Bad()
    try:
        output = pipeline.run(np.zeros((120, 160, 3), np.uint8))
        assert output.seg is None and output.lift is None
        assert output.statuses["seg"].startswith("error:seg:RuntimeError:deliberate")
        assert output.statuses["depth"] == "OK"
        report = pipeline.warmup(np.zeros((120, 160, 3), np.uint8))
        assert report["errors"]
    finally:
        pipeline.close()


def test_backends_receive_one_explicit_device_including_fusion(monkeypatch, tmp_path):
    import live.model_setup as setup
    calls = {}
    def factory(name):
        def build(**kwargs):
            calls[name] = kwargs
            return SimpleNamespace(preflight=lambda: [])
        return build
    monkeypatch.setattr(setup, "configure_inference", lambda config: {
        "requested_device": config.device, "resolved_device": "cuda:1", "cpu_threads": 2})
    monkeypatch.setattr(setup, "check_weights", lambda *args: [])
    monkeypatch.setattr(setup, "_yolo_weights", lambda root: root / "detector.pt")
    monkeypatch.setattr(setup, "SegFormerBackend", factory("seg"))
    monkeypatch.setattr(setup, "DepthAnythingBackend", factory("depth"))
    monkeypatch.setattr(setup, "YoloDetectorBackend", factory("detector"))
    monkeypatch.setattr(setup, "MobileSAMBackend", factory("sam"))
    monkeypatch.setattr(setup, "load_tuned_fusion_config", lambda *args, **kwargs: SimpleNamespace(enabled=True))
    monkeypatch.setattr(setup, "wrap_seg_with_fusion", lambda *args: SimpleNamespace())
    seg, depth, detector = setup.build_backends(tmp_path, "indoor", "fast", "fusion.json", device="cuda:1", cpu_threads=2)
    assert set(calls) == {"seg", "depth", "detector", "sam"}
    assert all(call["device"] == "cuda:1" for call in calls.values())
    assert all(backend.execution_report["resolved_device"] == "cuda:1" for backend in (seg, depth, detector))


def test_detector_passes_resolved_torch_device_without_vendor_thread_reset(monkeypatch, tmp_path):
    """Ultralytics select_device bypasses global side effects for torch.device."""
    import sys
    from perception.detector_backend import YoloDetectorBackend
    class Device:
        def __init__(self, name):
            self.name = name
    state = {"threads": 2, "devices": []}
    class Model:
        def predict(self, image, **kwargs):
            device = kwargs["device"]
            # Mirror installed select_device's first guard and CPU reset.
            if not isinstance(device, Device):
                state["threads"] = 8
            state["devices"].append(device)
            return []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=Device))
    backend = YoloDetectorBackend(weights=tmp_path / "local.pt", device="cuda:1")
    backend._model = Model()
    assert backend.predict(np.zeros((8, 8, 3), np.uint8)) == []
    assert state["threads"] == 2
    assert state["devices"][0].name == "cuda:1"


@pytest.mark.parametrize("backend_name", ["seg", "depth"])
@pytest.mark.parametrize("parallel", [False, True])
def test_native_model_has_inference_context_on_worker_and_restores_after_error(backend_name, parallel):
    """The native call gets its own context even on a persistent worker."""
    from perception.seg_backend import SegFormerBackend
    from perception.depth_backend import DepthAnythingBackend

    state = threading.local()
    calls = []

    @contextmanager
    def inference_mode():
        previous = getattr(state, "inference", False)
        state.inference = True
        try:
            yield
        finally:
            state.inference = previous

    class Model:
        def __call__(self, **inputs):
            calls.append((getattr(state, "inference", False), threading.get_ident()))
            raise RuntimeError("native model failed")

    def processor(*, images, **kwargs):
        # The parallel snapshot is immutable, but processor input must be safe
        # for tensor libraries that expose it through a writable view.
        assert images.flags.writeable
        return {"pixel_values": SimpleNamespace(to=lambda device: images)}

    backend = SegFormerBackend() if backend_name == "seg" else DepthAnythingBackend()
    backend._model = Model()
    backend._processor = processor
    backend._torch = SimpleNamespace(inference_mode=inference_mode)
    executor = SameFrameExecutor(parallel=parallel)
    try:
        result = executor.run({backend_name: backend}, np.zeros((4, 4, 3), np.uint8))
        assert isinstance(result[backend_name].error, RuntimeError)
        assert str(result[backend_name].error) == "native model failed"
        assert calls[0][0] is True
        assert (calls[0][1] != threading.get_ident()) is parallel
        assert not getattr(state, "inference", False)
        # Reusing the same worker after an exception must not leak its context.
        backend._processor = lambda **kwargs: (_ for _ in ()).throw(
            AssertionError(f"context leaked: {getattr(state, 'inference', False)}")
        )
        second = executor.run({backend_name: backend}, np.zeros((4, 4, 3), np.uint8))
        assert str(second[backend_name].error) == "context leaked: False"
    finally:
        executor.close()
        for worker in executor._threads:
            worker.join(timeout=1)


@pytest.mark.parametrize("parallel", [False, True])
def test_deadline_after_inference_skips_geometry_without_advancing_temporal_state(monkeypatch, parallel):
    pipeline = _pipeline(parallel)
    clock = {"now": 10.0}
    monkeypatch.setattr("perception.pipeline.time.monotonic", lambda: clock["now"])
    original_run = pipeline._execution.run

    def finish_late(*args, **kwargs):
        outputs = original_run(*args, **kwargs)
        clock["now"] = 11.0
        return outputs

    monkeypatch.setattr(pipeline._execution, "run", finish_late)
    monkeypatch.setattr("perception.pipeline.lift_frame", lambda *args, **kwargs: pytest.fail("expired geometry ran"))
    estimator_before = deepcopy(pipeline.estimator.__dict__)
    rng_before = deepcopy(pipeline.rng.bit_generator.state)
    try:
        output = pipeline.run(np.zeros((120, 160, 3), np.uint8), deadline_s=11.0)
        assert all(output.statuses[stage] == "OK" for stage in ("seg", "depth", "detector"))
        assert output.statuses["freshness"] == "expired:before geometry"
        assert output.statuses["lift"] == "skipped:frame expired before geometry"
        assert output.seg is not None and output.depth is not None
        assert output.lift is None and output.certified_final is None
        assert output.pessimistic_pointmap_g is None and output.detector_veto is None
        assert output.timings["lift"] == 0.0
        assert pipeline.estimator.__dict__ == estimator_before
        assert pipeline.rng.bit_generator.state == rng_before
    finally:
        pipeline.close()


def test_deadline_expired_before_inference_does_not_call_models(monkeypatch):
    pipeline = _pipeline()
    monkeypatch.setattr("perception.pipeline.time.monotonic", lambda: 11.0)
    monkeypatch.setattr(pipeline._execution, "run", lambda *args, **kwargs: pytest.fail("expired models ran"))
    try:
        output = pipeline.run(np.zeros((120, 160, 3), np.uint8), deadline_s=11.0)
        assert output.statuses["freshness"] == "expired:before inference"
        assert all(output.statuses[stage] == "skipped:frame expired"
                   for stage in ("seg", "depth", "detector", "lift"))
        assert output.seg is None and output.depth is None and output.lift is None
    finally:
        pipeline.close()


@pytest.mark.parametrize("deadline", [True, False, np.bool_(True), float("nan"), float("inf"), "11"])
def test_invalid_deadline_fails_closed_before_inference(monkeypatch, deadline):
    pipeline = _pipeline()
    monkeypatch.setattr(pipeline._execution, "run", lambda *args, **kwargs: pytest.fail("invalid deadline models ran"))
    try:
        output = pipeline.run(np.zeros((120, 160, 3), np.uint8), deadline_s=deadline)
        assert output.statuses["input"].startswith("error:input:deadline")
        assert output.seg is None and output.depth is None and output.lift is None
    finally:
        pipeline.close()


@pytest.mark.parametrize("operation", ["frame", "warmup"])
def test_reset_rejects_active_frame_or_warmup_without_mutating_state(operation):
    pipeline = _pipeline()
    entered, release = threading.Event(), threading.Event()
    original_depth = pipeline.depth
    errors = []

    class BlockingDepth:
        def predict(self, image):
            entered.set()
            assert release.wait(5)
            return original_depth.predict(image)

    pipeline.depth = BlockingDepth()
    estimator = pipeline.estimator
    initial_rng = deepcopy(pipeline.rng.bit_generator.state)

    def run():
        try:
            method = pipeline.run if operation == "frame" else pipeline.warmup
            method(np.zeros((120, 160, 3), np.uint8))
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert entered.wait(2)
        with pytest.raises(RuntimeError, match="cannot reset"):
            pipeline.reset()
        assert pipeline.estimator is estimator
        assert pipeline.rng.bit_generator.state == initial_rng
        release.set()
        worker.join(timeout=5)
        assert not worker.is_alive() and errors == []
        pipeline.reset()
        assert pipeline.estimator is not estimator
        assert pipeline.rng.bit_generator.state == initial_rng
    finally:
        release.set()
        worker.join(timeout=5)
        pipeline.close()

