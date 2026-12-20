import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from gymnasium.utils.env_checker import check_env

from arena import ArenaConfig, SoccarEnv
from reward import DisciplinedReward, predicts_low_shot


class SoccarTests(unittest.TestCase):
    def test_gymnasium_contract(self):
        env = SoccarEnv(ArenaConfig())
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    def test_physics_goal_and_reward_signs_in_both_nets(self):
        env = SoccarEnv(ArenaConfig(opponent="chase"))
        start = env.starts.apply
        try:
            for direction in (-1, 1):
                def rolling_goal(state, info):
                    start(state, info)
                    state.ball.position[:] = (0, direction * 4950, 93.15)
                    state.ball.linear_velocity[:] = (0, direction * 2400, 0)

                with patch.object(env.starts, "apply", rolling_goal):
                    for team in (0, 1):
                        with self.subTest(direction=direction, team=team):
                            env.reset(seed=42, options={"team": team, "scenario": "kickoff"})
                            for _ in range(10):
                                _, reward, goal, timeout, info = env.step(8)  # neutral
                                if goal or timeout:
                                    break
                            scores = (direction > 0) == (team == 0)
                            self.assertTrue(goal)
                            self.assertFalse(timeout)
                            self.assertEqual(info["scored"], int(scores))
                            self.assertEqual(info["conceded"], int(not scores))
                            self.assertGreater(reward if scores else -reward, 9.0)
        finally:
            env.close()

    def test_save_requires_a_defensive_touch_and_live_threat(self):
        env = SoccarEnv(ArenaConfig())
        try:
            env.reset(seed=42, options={"team": 0, "scenario": "defense"})
            initial = deepcopy(env.rlgym.state)
            initial.ball.position[:] = (0, -4200, 93.15)
            initial.ball.linear_velocity[:] = (0, -2000, 0)
            next_state = deepcopy(initial)
            next_state.tick_count += 8
            next_state.ball.linear_velocity[:] = (100, 1100, 0)
            agents = env.rlgym.agents
            not_done = dict.fromkeys(agents, False)
            for contact in (False, True):
                reward = DisciplinedReward()
                reward.reset(agents, initial, {})
                next_state.cars[env.learner].ball_touches = int(contact)
                reward.get_rewards(agents, next_state, not_done, not_done, {})
                self.assertEqual(reward.last_terms[env.learner]["save"] > 0, contact)
            self.assertFalse(predicts_low_shot((1700, -4200, 93.15, 0, -2000, 0), -1))
            self.assertFalse(predicts_low_shot((0, -4200, 1300, 0, -2000, 0), -1))
        finally:
            env.close()

    def test_moving_goal_side_beats_camping_or_chasing_from_ahead(self):
        env = SoccarEnv(ArenaConfig())
        try:
            env.reset(seed=23, options={"team": 0, "scenario": "defense"})
            state = deepcopy(env.rlgym.state)
            state.ball.position[:] = (0, -3000, 93.15)
            state.ball.linear_velocity[:] = (0, -900, 0)
            state.cars[env.learner].physics.position[:] = (1600, -3800, 17)
            agents = env.rlgym.agents
            not_done = dict.fromkeys(agents, False)
            terms = []
            for x, y in ((1600, -3800), (0, -2250), (0, -3720)):
                reward = DisciplinedReward()
                reward.reset(agents, state, {})
                following = deepcopy(state)
                following.tick_count += 8
                following.cars[env.learner].physics.position[:] = (x, y, 17)
                reward.get_rewards(agents, following, not_done, not_done, {})
                terms.append(reward.last_terms[env.learner]["position"])
            self.assertLessEqual(terms[0], 0)
            self.assertGreater(terms[2], max(terms[0], terms[1], 0))
        finally:
            env.close()

    def test_spawn_vector_preserves_timeout_and_terminal_observation(self):
        from vector_env import ArenaVecEnv

        env = ArenaVecEnv(ArenaConfig(no_touch_seconds=1, timeout_seconds=1), 2)
        try:
            env.seed(59)
            env.set_options({"team": 0, "scenario": "kickoff"})
            first = env.reset()
            env.seed(59)
            env.set_options({"team": 0, "scenario": "kickoff"})
            np.testing.assert_array_equal(first, env.reset())
            for _ in range(20):
                obs, _, done, infos = env.step(np.array([8, 8]))
                if done.any():
                    break
            self.assertTrue(done.all())
            for i, info in enumerate(infos):
                self.assertTrue(info["TimeLimit.truncated"])
                self.assertEqual(info["episode"]["timeout"], 1)
                self.assertEqual(info["terminal_observation"].shape, (92,))
                self.assertFalse(np.array_equal(obs[i], info["terminal_observation"]))
        finally:
            env.close()
