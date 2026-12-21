"""Decoder metadata, camera geometry changes, and partial startup cleanup."""
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from live.runner import LiveConfig, LiveRunner
from live.source import SourceInfo, VideoSource


class Capture:
    def __init__(self, properties=None, frame=None):
        self.properties = {cv2.CAP_PROP_FRAME_WIDTH: 160, cv2.CAP_PROP_FRAME_HEIGHT: 120,
                           cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: 100}
        self.properties.update(properties or {})
        self.frame = frame
        self.releases = 0

    def isOpened(self):
        return True

    def get(self, key):
        value = self.properties[key]
        if isinstance(value, Exception):
            raise value
        return value

    def read(self):
        return True, self.frame

    def release(self):
        self.releases += 1

    def set(self, *_):
        return False


@pytest.mark.parametrize("properties", [
    {cv2.CAP_PROP_FRAME_WIDTH: np.nan}, {cv2.CAP_PROP_FRAME_HEIGHT: np.inf},
    {cv2.CAP_PROP_FRAME_WIDTH: 0}, {cv2.CAP_PROP_FRAME_HEIGHT: OSError("metadata failed")},
])
def test_failed_metadata_open_releases_decoder(monkeypatch, properties):
    capture = Capture(properties)
    monkeypatch.setattr("live.source.cv2.VideoCapture", lambda *_: capture)
    source = VideoSource(0)
    with pytest.raises((RuntimeError, OSError)):
        source.open()
    assert capture.releases == 1 and source.cap is None


def test_missing_count_and_fps_are_bounded_metadata_fallbacks(monkeypatch):
    capture = Capture({cv2.CAP_PROP_FPS: np.nan, cv2.CAP_PROP_FRAME_COUNT: np.inf})
    monkeypatch.setattr("live.source.cv2.VideoCapture", lambda *_: capture)
    source = VideoSource(0)
    info = source.open()
    assert info.fps == 30 and info.frame_count == 0
    source.release()
    source.release()
    assert capture.releases == 1


@pytest.mark.parametrize("frame", [np.zeros((121, 160, 3), np.uint8),
    np.zeros((120, 160), np.uint8), np.zeros((120, 160, 3), np.float32)])
def test_changed_or_invalid_frame_cannot_reuse_old_intrinsics(frame):
    source = VideoSource(0)
    source.cap = Capture(frame=frame)
    source.info = SourceInfo("synthetic", True, 160, 120, 30, 0)
    with pytest.raises(RuntimeError):
        source.read()
    source.release()


def test_failed_rewind_is_reported():
    source = VideoSource("unused")
    source.cap = Capture()
    source.info = SourceInfo("synthetic", False, 160, 120, 30, 10)
    with pytest.raises(RuntimeError, match="could not rewind"):
        source.rewind()
    source.release()


def test_partial_startup_preserves_error_and_releases_all_other_resources(monkeypatch):
    released = []

    def initialize(self, _config):
        def fail():
            released.append("pipeline")
            raise OSError("cleanup failed")
        self.pipeline = SimpleNamespace(close=fail)
        self.speech = SimpleNamespace(stop=lambda: released.append("speech"))
        self.db = SimpleNamespace(close=lambda: released.append("db"))
        self.source = SimpleNamespace(release=lambda: released.append("source"))
        raise ValueError("original startup failure")

    monkeypatch.setattr(LiveRunner, "_initialize", initialize)
    with pytest.raises(ValueError, match="original startup failure"):
        LiveRunner(LiveConfig(hfov_deg=75))
    assert released == ["pipeline", "speech", "db", "source"]


@pytest.mark.parametrize("field,value", [("max_frames", 1.5), ("start_frame", True),
    ("grid_every", 1.5), ("max_map_cells", 100.5), ("camera_width", -1),
    ("arrival_distance_m", np.nan), ("hfov_deg", 0), ("hfov_deg", 180), ("hfov_deg", np.nan),
    ("device", "invalid")])
def test_invalid_runtime_arguments_fail_before_opening_any_source(field, value, monkeypatch):
    opened = []
    monkeypatch.setattr(LiveRunner, "_open_source", lambda _: opened.append(True))
    with pytest.raises(ValueError):
        LiveRunner(replace(LiveConfig(hfov_deg=75, enable_db=False), **{field: value}))
    assert not opened
