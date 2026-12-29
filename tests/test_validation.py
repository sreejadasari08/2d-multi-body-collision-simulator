import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from collision_simulator import Disk, calculate_system_metrics, resolve_disk_collisions

class CollisionValidationTests(unittest.TestCase):
    def pair(self, restitution, friction, va, vb):
        return [
            Disk(1, [2.0, 2.0], va, 0.5, 1.0, restitution=restitution, friction=friction),
            Disk(2, [3.0, 2.0], vb, 0.5, 1.0, restitution=restitution, friction=friction),
        ]

    def test_elastic_head_on_conserves_energy_and_momentum(self):
        disks = self.pair(1.0, 0.0, [1.0, 0.0], [-1.0, 0.0])
        before = calculate_system_metrics(disks)
        resolve_disk_collisions(disks, 0.0, [])
        after = calculate_system_metrics(disks)
        self.assertTrue(np.allclose(before[1], after[1], atol=1e-8))
        self.assertAlmostEqual(before[0], after[0], places=7)

    def test_perfectly_inelastic_head_on_does_not_increase_energy(self):
        disks = self.pair(0.0, 0.0, [1.0, 0.0], [-1.0, 0.0])
        before = calculate_system_metrics(disks)
        resolve_disk_collisions(disks, 0.0, [])
        after = calculate_system_metrics(disks)
        self.assertTrue(np.allclose(before[1], after[1], atol=1e-8))
        self.assertLessEqual(after[0], before[0] + 1e-7)

if __name__ == "__main__":
    unittest.main()
