from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
LANE_CHANGE_TIME_MAX = 10.
LANE_CHANGE_START_TIME = 0.5

ROAD_EDGE_STD_MAX = 0.65
ROAD_EDGE_DIST_MAX = 2.0  # meters past ego lane line (standard lane ~3.3-3.7 m, Prius width ~1.76 m)
ROAD_EDGE_OUTER_LANE_PROB_MAX = 0.25
ROAD_EDGE_EGO_LANE_PROB_MIN = 0.20
ROAD_EDGE_LOOKAHEAD_IDXS = 11  # ModelConstants.X_IDXS[:11] = 0..18.75 m ahead


def get_road_edges_detected(model_data) -> tuple[bool, bool]:
  if (model_data is None or len(model_data.laneLines) < 4 or len(model_data.roadEdges) < 2 or
      len(model_data.laneLineProbs) < 4 or len(model_data.roadEdgeStds) < 2):
    return False, False

  # Convert capnp list readers/builders via list() before slicing
  l_edge_y = list(model_data.roadEdges[0].y)[:ROAD_EDGE_LOOKAHEAD_IDXS]
  l_line_y = list(model_data.laneLines[1].y)[:ROAD_EDGE_LOOKAHEAD_IDXS]
  r_line_y = list(model_data.laneLines[2].y)[:ROAD_EDGE_LOOKAHEAD_IDXS]
  r_edge_y = list(model_data.roadEdges[1].y)[:ROAD_EDGE_LOOKAHEAD_IDXS]

  left_edge = False
  n_left = min(len(l_line_y), len(l_edge_y))
  if n_left > 0:
    # Left coordinates are negative: edge further left than lane line gives positive separation
    l_dist = sum(ly - ey for ly, ey in zip(l_line_y[:n_left], l_edge_y[:n_left], strict=True)) / n_left
    left_edge = bool(
      model_data.roadEdgeStds[0] < ROAD_EDGE_STD_MAX and
      model_data.laneLineProbs[1] > ROAD_EDGE_EGO_LANE_PROB_MIN and
      model_data.laneLineProbs[0] < ROAD_EDGE_OUTER_LANE_PROB_MAX and
      l_dist < ROAD_EDGE_DIST_MAX
    )

  right_edge = False
  n_right = min(len(r_line_y), len(r_edge_y))
  if n_right > 0:
    # Right coordinates are positive: edge further right than lane line gives positive separation
    r_dist = sum(ey - ry for ry, ey in zip(r_line_y[:n_right], r_edge_y[:n_right], strict=True)) / n_right
    right_edge = bool(
      model_data.roadEdgeStds[1] < ROAD_EDGE_STD_MAX and
      model_data.laneLineProbs[2] > ROAD_EDGE_EGO_LANE_PROB_MIN and
      model_data.laneLineProbs[3] < ROAD_EDGE_OUTER_LANE_PROB_MAX and
      r_dist < ROAD_EDGE_DIST_MAX
    )

  return left_edge, right_edge


def is_road_edge_blocked(model_data, direction) -> bool:
  left_edge, right_edge = get_road_edges_detected(model_data)
  return ((left_edge and direction == LaneChangeDirection.left) or
          (right_edge and direction == LaneChangeDirection.right))


class DesireHelper:
  def __init__(self):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self.prev_steering_pressed = False
    self.steering_pressed = False
    self.left_edge_detected = False
    self.right_edge_detected = False
    self.desire = log.Desire.none

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def update(self, carstate, lateral_active, lane_change_prob, model_data=None):
    v_ego = carstate.vEgo
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN
    self.left_edge_detected, self.right_edge_detected = get_road_edges_detected(model_data)

    # only count steering presses that start after engaging
    self.steering_pressed = lateral_active and carstate.steeringPressed and (self.steering_pressed or not self.prev_steering_pressed)
    self.prev_steering_pressed = carstate.steeringPressed

    if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
    else:
      if self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and not below_lane_change_speed:
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        # Initialize lane change direction to prevent UI alert flicker
        self.lane_change_direction = self.get_lane_change_direction(carstate)

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        # Update lane change direction
        self.lane_change_direction = self.get_lane_change_direction(carstate)

        torque_applied = self.steering_pressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        blindspot_detected = ((carstate.leftBlindspot and self.lane_change_direction == LaneChangeDirection.left) or
                              (carstate.rightBlindspot and self.lane_change_direction == LaneChangeDirection.right))
        road_edge_detected = ((self.left_edge_detected and self.lane_change_direction == LaneChangeDirection.left) or
                              (self.right_edge_detected and self.lane_change_direction == LaneChangeDirection.right))

        if not one_blinker or below_lane_change_speed:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif torque_applied and not blindspot_detected and not road_edge_detected:
          self.lane_change_state = LaneChangeState.laneChangeStarting
          self.lane_change_timer = 0.0

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL

        if lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
          self.lane_change_timer = 0.0
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none

    self.prev_one_blinker = one_blinker and lateral_active

    self.desire = log.Desire.none
    if self.lane_change_state == LaneChangeState.laneChangeStarting:
      if self.lane_change_direction == LaneChangeDirection.left:
        self.desire = log.Desire.laneChangeLeft
      elif self.lane_change_direction == LaneChangeDirection.right:
        self.desire = log.Desire.laneChangeRight
