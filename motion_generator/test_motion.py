"""CPU integration tests: python -B -m unittest motion_generator.test_motion."""
import io
import unittest

import numpy as np

from .plant import Plant, Task
from .search import evaluate, reference, search, validate


class MotionTest(unittest.TestCase):
    def test_parameters(self):
        for bad in (0., np.nan, .31):
            with self.assertRaises(ValueError):
                Task('jump', target=bad)
        for sign in (-2., 2.):
            task = Task('jump', target=.005)
            _, height, force = task.decode(np.full(9, sign))
            self.assertTrue(np.isfinite(force).all())
            self.assertTrue(np.all((height >= .1) & (height <= .25)))

    def test_height_roundtrip(self):
        plant = Plant(Task())
        ranks = []
        best = search(plant, population=4, iterations=1, refine=1,
                      progress=lambda _, candidate: ranks.append(candidate.rank))
        self.assertLessEqual(ranks[1], ranks[0])
        result, data = validate(plant, best)
        self.assertFalse(result.failures, result)
        self.assertLess(result.metrics['replay_max_abs'], 1e-6)
        buf = io.BytesIO()
        np.savez_compressed(buf, **reference(plant, data))
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as clip:
            self.assertNotIn('control', clip)
            self.assertNotIn('torque', clip)
            self.assertEqual(clip['joint_pos'].shape, (201, len(clip['joint_names'])))
            np.testing.assert_allclose(np.diff(clip['time']), .01)
            np.testing.assert_allclose(np.linalg.norm(clip['root_quat_w'], axis=1), 1.)
            np.testing.assert_allclose(clip['command'][:, 1:], 0.)
        data['other_contact'][1] = True
        self.assertIn('contacts', evaluate(plant, data, best.z).failures)

    def test_wrench_channels(self):
        for task in (Task(), Task('jump', target=.05)):
            for channel in range(3):
                z = np.zeros(task.dimensions + 18)
                z[task.dimensions + channel::3] = 1.
                residual = task.residual(z)
                self.assertGreater(residual[:, channel].max(), 0.)
                np.testing.assert_array_equal(residual[[0, -1]], 0.)
                np.testing.assert_array_equal(np.delete(residual, channel, axis=1), 0.)

    def test_jump_snapshot_and_replay(self):
        plant = Plant(Task('jump', target=.05))
        z = np.zeros(9)
        data = plant.run(z)
        self.assertGreater(data['clearance'].min(1).max(), .025)
        self.assertTrue((~data['wheel_contacts'].any(1)).any())
        self.assertLess(plant.replay(data), 1e-6)
        np.testing.assert_allclose(plant.run(z)['qpos_next'], data['qpos_next'], atol=1e-9)


if __name__ == '__main__':
    unittest.main()
