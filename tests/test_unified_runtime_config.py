"""Experimental model selection must not reuse baseline calibration."""
from dataclasses import replace

import pytest

from live.runner import LiveConfig


def test_unified_checkpoint_requires_explicit_demo():
    cfg = LiveConfig(hfov_deg=45, unified_checkpoint="research.pt")
    with pytest.raises(ValueError, match="experimental"):
        cfg.validate()
    replace(cfg, demo=True).validate()


@pytest.mark.parametrize("artifact", ["calibration_bundle_json", "conformal_depth_json", "fusion_config_json"])
def test_unified_experiment_cannot_reuse_baseline_artifacts(artifact):
    cfg = LiveConfig(hfov_deg=45, demo=True, unified_checkpoint="research.pt", **{artifact: "old.json"})
    with pytest.raises(ValueError, match="cannot be reused"):
        cfg.validate()


def test_unified_architecture_override_cannot_be_silently_ignored():
    with pytest.raises(ValueError, match="requires unified_checkpoint"):
        LiveConfig(hfov_deg=45, unified_base_weights="base.pt").validate()
