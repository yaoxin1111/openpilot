import types

from openpilot.cereal import log
import openpilot.cereal.messaging as messaging
from openpilot.common.constants import CV
from openpilot.common.hardware import HARDWARE
from openpilot.common.test import OpenpilotTestCase
from opendbc.car.structs import car
from openpilot.selfdrive.controls.controlsd import should_pause_lat_on_blinker
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.desire_helper import (
  DesireHelper,
  LANE_CHANGE_SPEED_MIN,
  get_road_edges_detected,
  is_road_edge_blocked,
)
from openpilot.selfdrive.selfdrived.events import lane_change_blocked_alert

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
AudibleAlert = log.SelfdriveState.AudibleAlert


def _make_model(l_edge_y=-5.2, l_line_y=-1.7, r_line_y=1.7, r_edge_y=5.2,
                ll_probs=(0.8, 0.8, 0.8, 0.8), re_stds=(0.3, 0.3), n=33):
  msg = messaging.new_message('modelV2')
  mv = msg.modelV2
  mv.init('laneLines', 4)
  for i, y_val in enumerate((-5.0, l_line_y, r_line_y, 5.0)):
    mv.laneLines[i].y = [y_val] * n
  mv.init('roadEdges', 2)
  mv.roadEdges[0].y = [l_edge_y] * n
  mv.roadEdges[1].y = [r_edge_y] * n
  mv.laneLineProbs = list(ll_probs)
  mv.roadEdgeStds = list(re_stds)
  return mv


def _make_cs(v_ego=25 * CV.MPH_TO_MS, left_blinker=False, right_blinker=False,
             steering_pressed=False, steering_torque=0.0,
             left_blindspot=False, right_blindspot=False):
  cs = car.CarState.new_message()
  cs.vEgo = v_ego
  cs.leftBlinker = left_blinker
  cs.rightBlinker = right_blinker
  cs.steeringPressed = steering_pressed
  cs.steeringTorque = steering_torque
  cs.leftBlindspot = left_blindspot
  cs.rightBlindspot = right_blindspot
  return cs


def _make_curve_model(v, yaw_rate, t_vals=(0.0, 1.0, 2.0, 3.0)):
  return types.SimpleNamespace(
    position=types.SimpleNamespace(t=list(t_vals)),
    velocity=types.SimpleNamespace(x=[v] * len(t_vals)),
    orientationRate=types.SimpleNamespace(z=[yaw_rate] * len(t_vals)),
  )


class TestDesireHelperAndBundle(OpenpilotTestCase):

  def test_road_edge_blocks_left_lane_change(self):
    mv = _make_model(
      l_edge_y=-2.0, l_line_y=-1.7, r_line_y=1.7, r_edge_y=6.0,
      ll_probs=(0.01, 0.8, 0.8, 0.8), re_stds=(0.3, 0.3),
    )
    assert get_road_edges_detected(mv) == (True, False)
    assert is_road_edge_blocked(mv, LaneChangeDirection.left)
    assert not is_road_edge_blocked(mv, LaneChangeDirection.right)

    # Left nudge blocked
    dh = DesireHelper()
    dh.update(_make_cs(left_blinker=True), True, 0.0, mv)
    assert dh.lane_change_state == LaneChangeState.preLaneChange
    dh.update(_make_cs(left_blinker=True, steering_pressed=True, steering_torque=100.0), True, 0.0, mv)
    assert dh.lane_change_state == LaneChangeState.preLaneChange

    # Right nudge into open adjacent lane allowed
    dh_r = DesireHelper()
    dh_r.update(_make_cs(right_blinker=True), True, 0.0, mv)
    assert dh_r.lane_change_state == LaneChangeState.preLaneChange
    dh_r.update(_make_cs(right_blinker=True, steering_pressed=True, steering_torque=-100.0), True, 0.0, mv)
    assert dh_r.lane_change_state == LaneChangeState.laneChangeStarting

  def test_road_edge_blocks_right_lane_change(self):
    mv = _make_model(
      l_edge_y=-6.0, l_line_y=-1.7, r_line_y=1.7, r_edge_y=2.0,
      ll_probs=(0.8, 0.8, 0.8, 0.01), re_stds=(0.3, 0.3),
    )
    assert get_road_edges_detected(mv) == (False, True)
    assert not is_road_edge_blocked(mv, LaneChangeDirection.left)
    assert is_road_edge_blocked(mv, LaneChangeDirection.right)

    dh = DesireHelper()
    dh.update(_make_cs(right_blinker=True), True, 0.0, mv)
    assert dh.lane_change_state == LaneChangeState.preLaneChange
    dh.update(_make_cs(right_blinker=True, steering_pressed=True, steering_torque=-100.0), True, 0.0, mv)
    assert dh.lane_change_state == LaneChangeState.preLaneChange

  def test_adjacent_lane_not_blocked_with_low_outer_prob(self):
    mv = _make_model(
      l_edge_y=-5.2, l_line_y=-1.7, r_line_y=1.7, r_edge_y=5.2,
      ll_probs=(0.15, 0.8, 0.8, 0.15), re_stds=(0.5, 0.5),
    )
    assert get_road_edges_detected(mv) == (False, False)

  def test_uncertain_road_edge_not_blocked(self):
    # Use values strictly above float32(ROAD_EDGE_STD_MAX) since capnp stores Float32
    mv = _make_model(
      l_edge_y=-2.0, l_line_y=-1.7, r_line_y=1.7, r_edge_y=2.0,
      ll_probs=(0.01, 0.8, 0.8, 0.01), re_stds=(0.66, 0.80),
    )
    assert get_road_edges_detected(mv) == (False, False)

  def test_missing_or_empty_model_data_safe(self):
    assert get_road_edges_detected(None) == (False, False)
    empty_mv = messaging.new_message('modelV2').modelV2
    assert get_road_edges_detected(empty_mv) == (False, False)

  def test_lane_change_blocked_alert_text(self):
    cp = car.CarParams.new_message()
    mv = _make_model()
    mv.meta.laneChangeDirection = LaneChangeDirection.left
    sm = {'modelV2': mv}

    bs_alert = lane_change_blocked_alert(cp, _make_cs(left_blindspot=True), sm, False, 0, 0)
    expected_bs = "Car in Blindspot" if HARDWARE.get_device_type() == 'mici' else "Car Detected in Blindspot"
    assert bs_alert.alert_text_1 == expected_bs
    assert bs_alert.audible_alert == AudibleAlert.prompt

    re_alert = lane_change_blocked_alert(cp, _make_cs(left_blindspot=False), sm, False, 0, 0)
    assert re_alert.alert_text_1 == "Road Edge Detected"
    assert re_alert.audible_alert == AudibleAlert.none

  def test_pause_lat_on_blinker(self):
    assert should_pause_lat_on_blinker(_make_cs(v_ego=15 * CV.MPH_TO_MS, left_blinker=True))
    assert should_pause_lat_on_blinker(_make_cs(v_ego=15 * CV.MPH_TO_MS, right_blinker=True))
    assert not should_pause_lat_on_blinker(_make_cs(v_ego=15 * CV.MPH_TO_MS))
    # Add small epsilon since capnp carState.vEgo is Float32 (round-trips slightly below float64)
    assert not should_pause_lat_on_blinker(_make_cs(v_ego=LANE_CHANGE_SPEED_MIN + 0.01, left_blinker=True))
    assert not should_pause_lat_on_blinker(_make_cs(v_ego=25 * CV.MPH_TO_MS, right_blinker=True))

  def test_curve_speed_thresholds(self):
    cs_low = CurveSpeed(dt=0.05)
    for _ in range(40):
      out = cs_low.update(_make_curve_model(v=18.0, yaw_rate=0.1), roll=0.0)  # 1.8 m/s^2
    assert out == 0.0

    cs_high = CurveSpeed(dt=0.05)
    for _ in range(40):
      out = cs_high.update(_make_curve_model(v=20.0, yaw_rate=0.121), roll=0.0)  # 2.42 m/s^2
    assert abs(out - (-0.7)) < 1e-6
