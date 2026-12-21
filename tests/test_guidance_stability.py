"""Direction confirmation must never retain stale or contradictory movement."""
from copy import deepcopy

import pytest

from live.guidance_stability import GuidanceStabilizer
from planning.guidance import Guidance


def _guidance(heading=0., decision="GUIDE"):
    return Guidance(
        decision=decision, heading_deg=heading, lookahead_point_g=(.2, 2., 0.),
        distance_to_turn_m=1.4, left_clearance_m=.8, right_clearance_m=.9,
        nearest_obstacle={"label": "person", "distance_nominal_m": 2.3,
                          "distance_lower_m": 1.9, "distance_upper_m": 2.8},
        reasons=["current evidence"], abstain_features={"plane_status": "OK"},
        timings={"planning": 2.},
    )


def test_default_gate_confirms_two_observations_and_returns_exact_current_guidance():
    gate = GuidanceStabilizer()
    first, second = _guidance(22), _guidance(29)
    assert gate.filter(first, 10., now=10.1).decision == "STOP_UNCLEAR"
    assert gate.filter(second, 10.2, now=10.3) is second
    assert second.heading_deg == 29


def test_pending_stop_preserves_current_telemetry_and_does_not_mutate_input():
    current = _guidance(-35)
    original = deepcopy(current)
    result = GuidanceStabilizer().filter(current, 10., now=10.1)
    assert current == original
    assert result is not current and result.decision == "STOP_UNCLEAR"
    assert result.heading_deg == result.distance_to_turn_m == 0
    assert result.lookahead_point_g == (0., 0., 0.)
    assert result.reasons == ["confirming movement direction", "current evidence"]
    assert result.nearest_obstacle == current.nearest_obstacle
    assert result.abstain_features == current.abstain_features
    assert result.timings == current.timings
    assert result.left_clearance_m == current.left_clearance_m


def test_rapid_left_right_alternation_never_releases_guide():
    gate = GuidanceStabilizer()
    for index, heading in enumerate([-30, 30] * 8):
        timestamp = 10. + index / 10
        assert gate.filter(_guidance(heading), timestamp, now=timestamp + .01).decision == "STOP_UNCLEAR"


@pytest.mark.parametrize("decision", ["STOP_UNCLEAR", "STOP_BLOCKED", "CAUTION"])
def test_stop_and_fresh_caution_are_immediate_and_clear_confirmation(decision):
    gate = GuidanceStabilizer()
    gate.filter(_guidance(20), 10., now=10.01)
    urgent = _guidance(25, decision)
    assert gate.filter(urgent, 10.1, now=10.11) is urgent
    assert gate.filter(_guidance(26), 10.2, now=10.21).decision == "STOP_UNCLEAR"


@pytest.mark.parametrize("decision", ["STOP_UNCLEAR", "STOP_BLOCKED"])
def test_stop_is_immediate_even_if_capture_time_is_invalid(decision):
    current = _guidance(0, decision)
    assert GuidanceStabilizer().filter(current, float("nan"), now=float("nan")) is current


@pytest.mark.parametrize("decision", ["GUIDE", "CAUTION"])
@pytest.mark.parametrize("capture,now", [(10., 11.), (10., 12.), (11., 10.),
    (float("nan"), 10.), (10., float("inf")), (True, 1.), (10., False)])
def test_stale_or_invalid_movement_is_stopped_without_counting_evidence(decision, capture, now):
    gate = GuidanceStabilizer()
    assert gate.filter(_guidance(20, decision), capture, now=now).decision == "STOP_UNCLEAR"
    assert gate.filter(_guidance(21), 20., now=20.01).decision == "STOP_UNCLEAR"


@pytest.mark.parametrize("confirmations", [1, 2])
def test_duplicate_frame_cannot_confirm_or_reauthorize_after_reset(confirmations):
    gate = GuidanceStabilizer(confirmations=confirmations)
    gate.filter(_guidance(20), 10., now=10.01)
    gate.reset()
    assert gate.filter(_guidance(21), 10., now=10.02).decision == "STOP_UNCLEAR"
    assert gate.filter(_guidance(21), 10., now=10.03).decision == "STOP_UNCLEAR"


def test_out_of_order_capture_clears_evidence_without_lowering_watermark():
    gate = GuidanceStabilizer()
    gate.filter(_guidance(20), 10., now=10.01)
    assert gate.filter(_guidance(21), 9.9, now=10.02).decision == "STOP_UNCLEAR"
    assert gate.filter(_guidance(22), 10., now=10.03).decision == "STOP_UNCLEAR"
    assert gate.filter(_guidance(23), 10.1, now=10.11).decision == "STOP_UNCLEAR"
    latest = _guidance(24)
    assert gate.filter(latest, 10.2, now=10.21) is latest


def test_expired_previous_evidence_cannot_confirm_fresh_frame():
    gate = GuidanceStabilizer()
    gate.filter(_guidance(20), 10., now=10.01)
    # Capture gap is under one second, but previous evidence has expired now.
    assert gate.filter(_guidance(21), 10.9, now=11.).decision == "STOP_UNCLEAR"
    latest = _guidance(22)
    assert gate.filter(latest, 11.1, now=11.11) is latest


def test_capture_gap_at_deadline_starts_new_confirmation():
    gate = GuidanceStabilizer()
    gate.filter(_guidance(20), 10., now=10.)
    assert gate.filter(_guidance(21), 11., now=11.).decision == "STOP_UNCLEAR"


def test_pending_confirmation_checks_original_anchor_and_previous_heading():
    gate = GuidanceStabilizer(confirmations=3)
    for timestamp, heading in [(10., 20), (10.1, 30), (10.2, 40)]:
        assert gate.filter(_guidance(heading), timestamp, now=timestamp + .01).decision == "STOP_UNCLEAR"
    assert gate.filter(_guidance(41), 10.3, now=10.31).decision == "STOP_UNCLEAR"
    latest = _guidance(42)
    assert gate.filter(latest, 10.4, now=10.41) is latest


def test_previous_heading_check_prevents_swing_across_pending_anchor():
    gate = GuidanceStabilizer(confirmations=3)
    gate.filter(_guidance(40), 10., now=10.)
    gate.filter(_guidance(25), 10.1, now=10.1)
    # 55 is within 15 of anchor 40, but 30 away from previous heading 25.
    assert gate.filter(_guidance(55), 10.2, now=10.2).decision == "STOP_UNCLEAR"


def test_confirmed_direction_can_change_gradually_but_abrupt_turn_reconfirms():
    gate = GuidanceStabilizer()
    gate.filter(_guidance(20), 10., now=10.)
    for timestamp, heading in [(10.1, 25), (10.2, 35), (10.3, 45)]:
        current = _guidance(heading)
        assert gate.filter(current, timestamp, now=timestamp) is current
    assert gate.filter(_guidance(65), 10.4, now=10.4).decision == "STOP_UNCLEAR"
    latest = _guidance(66)
    assert gate.filter(latest, 10.5, now=10.5) is latest


@pytest.mark.parametrize("first,second", [(10, 10.01), (-10, -10.01), (-10.01, -10), (10.01, 10)])
def test_heading_category_boundaries_require_new_confirmation(first, second):
    gate = GuidanceStabilizer()
    gate.filter(_guidance(first), 10., now=10.)
    assert gate.filter(_guidance(second), 10.1, now=10.1).decision == "STOP_UNCLEAR"


@pytest.mark.parametrize("heading", [float("nan"), float("inf"), -181, 181, True, "20"])
def test_invalid_heading_stops_and_clears_previous_evidence(heading):
    gate = GuidanceStabilizer()
    gate.filter(_guidance(20), 10., now=10.)
    assert gate.filter(_guidance(heading), 10.1, now=10.1).decision == "STOP_UNCLEAR"
    assert gate.filter(_guidance(21), 10.2, now=10.2).decision == "STOP_UNCLEAR"


def test_unknown_decision_stops_and_clears_previous_evidence():
    gate = GuidanceStabilizer()
    gate.filter(_guidance(20), 10., now=10.)
    assert gate.filter(_guidance(21, "GO"), 10.1, now=10.1).decision == "STOP_UNCLEAR"
    assert gate.filter(_guidance(22), 10.2, now=10.2).decision == "STOP_UNCLEAR"


def test_single_confirmation_configuration_accepts_current_fresh_frame():
    current = _guidance(-30)
    assert GuidanceStabilizer(confirmations=1).filter(current, 10., now=10.1) is current


@pytest.mark.parametrize("kwargs", [dict(confirmations=True), dict(confirmations=0),
    dict(confirmations=6), dict(confirmations=2.), dict(max_age_s=0),
    dict(max_age_s=float("nan")), dict(max_age_s=float("inf")), dict(max_age_s=True),
    dict(heading_tolerance_deg=-1), dict(heading_tolerance_deg=181),
    dict(heading_tolerance_deg=float("nan")), dict(heading_tolerance_deg=False)])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        GuidanceStabilizer(**kwargs)
