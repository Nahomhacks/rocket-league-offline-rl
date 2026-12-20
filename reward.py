"""A team-symmetric RLGym v2 reward for contested Soccar 1v1."""

from dataclasses import dataclass, replace
from math import hypot, sqrt
from typing import Any

from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import (
    BACK_WALL_Y, BALL_MAX_SPEED, BALL_RADIUS, BALL_RESTING_HEIGHT, CAR_MAX_SPEED,
    GOAL_CENTER_TO_POST, GOAL_HEIGHT, GRAVITY, ORANGE_TEAM, TICKS_PER_SECOND,
)


@dataclass(frozen=True)
class RewardWeights:
    goal: float = 10.0
    save: float = 0.55
    touch: float = 0.025
    ball_velocity: float = 0.20
    own_shot: float = 0.18
    shadow: float = 0.65
    approach: float = 0.24
    momentum: float = 0.0015  # per decision at repeat=8
    boost_pickup: float = 0.025
    first_touch: float = 0.5


MECHANICS_WEIGHTS = {"first_touch": 0.12, "touch": 0.005, "ball_velocity": 0.45, "save": 1.0}


def _unit(x: float) -> float:
    return max(0.0, min(1.0, x))


def predicts_low_shot(ball: tuple, side: int, horizon: float = 1.25) -> bool:
    """Conservative, no-wall-bounce proxy. side=-1 for blue net, +1 orange."""
    x, y, z, vx, vy, vz = ball
    if side * vy < 450.0:
        return False
    t = (side * BACK_WALL_Y - y) / vy
    if not 0.0 <= t <= horizon:
        return False
    z_at_line = max(BALL_RESTING_HEIGHT, z + vz * t - 0.5 * GRAVITY * t * t)
    return (abs(x + vx * t) < GOAL_CENTER_TO_POST - BALL_RADIUS
            and z_at_line < GOAL_HEIGHT - BALL_RADIUS)


def _ball(state: GameState) -> tuple:
    return tuple(map(float, (*state.ball.position, *state.ball.linear_velocity)))


def _attack_speed(ball: tuple) -> float:
    """Ball velocity projected toward the center of the attacking goal."""
    x, y, z, vx, vy, vz = ball
    dx, dy, dz = -x, BACK_WALL_Y - y, GOAL_HEIGHT / 2 - z
    return (dx * vx + dy * vy + dz * vz) / max(1.0, sqrt(dx * dx + dy * dy + dz * dz))


class DisciplinedReward(RewardFunction[AgentID, GameState, float]):
    def __init__(self, gamma: float = 0.995, weights: RewardWeights = RewardWeights(),
                 contact_curriculum: bool = False):
        self.gamma = gamma
        self.base_weights = weights
        self.weights = weights
        self.contact_curriculum = contact_curriculum
        self.last_terms: dict[AgentID, dict[str, float]] = {}

    def set_curriculum_progress(self, progress: float):
        self.weights = replace(self.base_weights, **{
            key: getattr(self.base_weights, key) + (target - getattr(self.base_weights, key)) * progress
            for key, target in MECHANICS_WEIGHTS.items()
        })

    @staticmethod
    def _context(agent: AgentID, state: GameState, ball: tuple) -> tuple:
        """Canonical coordinates: own net at -Y. Orange rotates 180 degrees."""
        car = state.cars[agent]
        s = -1 if car.team_num == ORANGE_TEAM else 1
        ball = tuple(a * b for a, b in zip(ball, (s, s, 1, s, s, 1))) if s < 0 else ball
        x, y, z = map(float, car.physics.position)
        return car, s, s * x, s * y, z, ball

    def _position(self, context: tuple) -> tuple[float, float, bool, float]:
        car, _, x, y, z, ball = context
        bx, by, bz, _, bvy, _ = ball
        distance = hypot(bx - x, by - y)
        # Measure goal side along the line between the ball and the own goal.
        gx, gy = bx, by + BACK_WALL_Y
        length = max(1.0, hypot(gx, gy))
        ux, uy = gx / length, gy / length
        goal_side = (bx - x) * ux + (by - y) * uy > 65.0
        # In a deeper emergency, shorten the desired gap. Stay out of the net.
        gap = min(1250.0, max(170.0, 0.34 * length))
        tx, ty = bx - ux * gap, max(-BACK_WALL_Y + 260.0, by - uy * gap)
        danger = _unit((1900.0 - by) / 4200.0) * (0.65 + 0.35 * _unit(-bvy / 1800.0))
        ground = _unit((720.0 - z) / 620.0)
        shadow = (danger * ground * (1.0 - _unit(hypot(x - tx, y - ty) / 2150.0))
                  if goal_side and y >= -BACK_WALL_Y + 30.0 else 0.0)
        # Give a new policy a gradient toward playable balls. Fade near the ball
        # and from the wrong side; a touch or goal provides the actual payoff.
        approach = ((1.0 - _unit(hypot(distance, bz - z) / 6800.0))
                    * (1.0 if goal_side else 0.25))
        potential = 0.0 if car.is_demoed else self.weights.shadow * shadow + self.weights.approach * approach
        return potential, danger, goal_side, distance

    def reset(self, agents: list[AgentID], initial_state: GameState, shared_info: dict[str, Any]) -> None:
        self._previous_ball = _ball(initial_state)
        self._previous_tick = initial_state.tick_count
        self._previous_boost = {a: initial_state.cars[a].boost_amount for a in agents}
        self._previous_demo = {a: initial_state.cars[a].is_demoed for a in agents}
        self._potential = {a: self._position(self._context(a, initial_state, self._previous_ball))[0]
                           for a in agents}
        self._last_touch = dict.fromkeys(agents, -TICKS_PER_SECOND)
        self._last_save = dict.fromkeys(agents, -2 * TICKS_PER_SECOND)
        self._episode_touched = set()
        self.last_terms = {}

    def get_rewards(self, agents: list[AgentID], state: GameState,
                    is_terminated: dict[AgentID, bool], is_truncated: dict[AgentID, bool],
                    shared_info: dict[str, Any]) -> dict[AgentID, float]:
        w = self.weights
        tick = state.tick_count
        ball = _ball(state)
        previous = self._previous_ball
        touched = {a for a in agents if state.cars[a].ball_touches > 0}
        rewards = {}
        self.last_terms = {}
        for agent in agents:
            context = self._context(agent, state, ball)
            car, side, x, y, _, attacking_ball = context
            potential, danger, goal_side, distance = self._position(context)
            # Preserve potential at timeouts: SB3 bootstraps truncated rollouts.
            # Use zero potential only for a real terminal transition.
            position = self.gamma * (0.0 if is_terminated[agent] else potential) - self._potential[agent]
            self._potential[agent] = potential
            scored = (1 if side * ball[1] > 0 else -1) if state.goal_scored else 0
            touch = save = directed = own_shot = momentum = pickup = 0.0
            if self.contact_curriculum:
                if agent in touched and agent not in self._episode_touched:
                    self._episode_touched.add(agent)
                    touch = w.first_touch
                if scored > 0 and agent not in self._episode_touched:
                    scored = 0
            if agent in touched and not state.goal_scored:
                if tick - self._last_touch[agent] >= TICKS_PER_SECOND // 4:
                    touch += w.touch
                    self._last_touch[agent] = tick
                # RLGym reports touch counts per decision, not their order.
                # Skip individual shot/clear attribution on contested touches.
                if len(touched) == 1:
                    px, py, pz, pvx, pvy, pvz = previous
                    old_attack = (side * px, side * py, pz, side * pvx, side * pvy, pvz)
                    gain = max(0.0, _attack_speed(attacking_ball)) - max(0.0, _attack_speed(old_attack))
                    directed = w.ball_velocity * _unit(gain / (0.5 * BALL_MAX_SPEED))
                    threatened = predicts_low_shot(previous, -side)
                    still_threatened = predicts_low_shot(ball, -side)
                    if (side * py < -BACK_WALL_Y / 3 and threatened and not still_threatened
                            and tick - self._last_save[agent] >= int(1.25 * TICKS_PER_SECOND)):
                        save = w.save
                        self._last_save[agent] = tick
                    if not threatened and still_threatened:
                        own_shot = -w.own_shot
            gain = float(car.boost_amount - self._previous_boost[agent])
            if not car.is_demoed and not state.goal_scored and goal_side and y >= -BACK_WALL_Y:
                # Reward momentum only when it closes a useful gap. Let the
                # policy brake, wait, or drive away without a direct penalty.
                bx, by, *_ = attacking_ball
                vx, vy, _ = map(float, car.physics.linear_velocity)
                if 350 < distance < 3000 and car.on_ground:
                    toward = side * (vx * (bx - x) + vy * (by - y)) / distance
                    momentum = (w.momentum * _unit(toward / (0.7 * CAR_MAX_SPEED))
                                * (1.0 - 0.65 * danger) * (tick - self._previous_tick) / 8)
                if gain > 0.0 and not self._previous_demo[agent] and self._previous_boost[agent] < 65.0:
                    # Net boost gain is observable. Cap at one small pad's
                    # value so a long detour to a full pad earns no premium.
                    pickup = w.boost_pickup * _unit(gain / 12.0) * (1.0 - danger)
            self._previous_boost[agent] = car.boost_amount
            self._previous_demo[agent] = car.is_demoed
            terms = dict(goal=w.goal * scored, position=position, touch=touch, save=save,
                         ball_velocity=directed, own_shot=own_shot, momentum=momentum, boost=pickup)
            self.last_terms[agent] = terms
            rewards[agent] = sum(terms.values())
        self._previous_ball = ball
        self._previous_tick = tick
        return rewards
