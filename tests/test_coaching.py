import unittest

import numpy as np

from arena import ArenaConfig, SoccarEnv
from coaching import SkillTeacher, full_matches, passes_guard


class CoachingTests(unittest.TestCase):
    def test_invalid_curriculum_is_rejected(self):
        for values in ((0,) * 6, (1,) * 5, (1, 1, 1, 1, 1, -1), (1, 1, 1, 1, 1, float("nan"))):
            with self.assertRaises(ValueError):
                ArenaConfig(scenario_weights=values)

    def test_recovery_resets_repeatably_and_teacher_controls_are_valid(self):
        env = SoccarEnv(ArenaConfig(scenario_weights=(0, 0, 0, 0, 0, 1)))
        try:
            for team in (0, 1):
                first, _ = env.reset(seed=97, options={"team": team})
                self.assertEqual(env.scenario, "recovery")
                self.assertGreater(env.rlgym.state.cars[env.learner].physics.position[2], 400)
                repeated, _ = env.reset(seed=97, options={"team": team})
                np.testing.assert_array_equal(first, repeated)
                teacher = SkillTeacher()
                for _ in range(30):
                    action = teacher.act(env)
                    self.assertTrue(env.action_space.contains(action))
                    obs, reward, done, truncated, _ = env.step(action)
                    self.assertTrue(np.isfinite(obs).all() and np.isfinite(reward))
                    if done or truncated:
                        break
        finally:
            env.close()

    def test_guard_rejects_kickoff_regression(self):
        from copy import deepcopy
        before = {name: dict(contact=5, conceded=2, recovered=3) for name in
                  ("kickoff", "attack", "defense", "air", "wall", "recovery")}
        after = deepcopy(before)
        self.assertTrue(passes_guard(before, after))
        after["kickoff"]["contact"] -= 1
        self.assertFalse(passes_guard(before, after))

    def test_timed_match_records_balanced_regulation_games(self):
        class Idle:
            def predict(self, obs, deterministic):
                return 8, None

        report = full_matches(Idle(), seed=91, games_per_opponent=2, regulation_seconds=4)
        for result in report.values():
            self.assertEqual([game["team"] for game in result["games"]], [0, 1])
            self.assertEqual(result["wins"] + result["ties"] + result["losses"], 2)
