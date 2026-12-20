import unittest

from verify import bursts, compare, gains, read_cases


class Evidence(unittest.TestCase):
    def test_coverage_and_aggregation(self):
        data = read_cases()
        self.assertEqual(len(data), 2124)
        scores = compare(data)["full"]
        self.assertAlmostEqual(sum(scores) / 5, 5.36627610983565, places=6)
        self.assertAlmostEqual(sum(scores[:3]) / 3, 3.2808230464, places=6)
        bursts()

    def test_direction(self):
        self.assertEqual(gains([2, 2, 0, 2, 0], [1] * 5), (100,) * 5)
