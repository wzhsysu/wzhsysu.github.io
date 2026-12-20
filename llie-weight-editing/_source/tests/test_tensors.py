import importlib.util
import unittest

if (
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("numpy") is None
):
    raise unittest.SkipTest("Optional tensor tests require PyTorch and NumPy")
import numpy as np
import torch

from demo import experiment
from llie_edit.curve import enhance
from llie_edit.models import SharedCurve
from llie_edit.modes import operators, scalar_projection
from llie_edit.replay import digest, make_delta, reconstruct


class KernelTests(unittest.TestCase):
    def test_signal_and_noise(self):
        stats, w, d = experiment()
        self.assertGreater(stats[1, 0, 0], stats[1, 1, 1])
        self.assertGreater(stats[2, 1, 1], stats[2, 0, 0])
        self.assertGreater(d.norm().item(), 0)
        for vector in [
            torch.ones(3, 3),
            torch.tensor([[1.0, 0.0, -1.0]]).expand(3, 3),
            torch.tensor([[1.0], [0.0], [-1.0]]).expand(3, 3),
        ]:
            self.assertLess((d * vector).sum((-2, -1)).abs().max().item(), 1e-5)
        self.assertTrue(
            (d.flatten(1).norm(dim=1) <= 0.18001 * w.flatten(1).norm(dim=1)).all()
        )
        self.assertAlmostEqual(
            ((d - scalar_projection(w, d)) * w).sum().item(), 0, places=5
        )

    def test_groups(self):
        s = torch.eye(4).expand(3, 3, 4, 4).clone()
        s[:, 2] *= 0.4
        plus, minus = operators(s, groups=2)
        self.assertEqual(plus.shape, (2, 2, 2))
        self.assertTrue(torch.all(plus.diagonal(dim1=1, dim2=2) > 0))
        self.assertEqual(minus.norm().item(), 0)

    def test_reject_bad_input(self):
        a = np.ones(4, dtype=np.float32)
        b = a * 1.066
        meta = {"start": digest(a), "edited": digest(b)}
        d = make_delta(a, b)
        np.testing.assert_array_equal(b, reconstruct(a, d, meta))
        with self.assertRaises(ValueError):
            reconstruct(a + 1, d, meta)
        with self.assertRaises(ValueError):
            reconstruct(a, d + 0.01, meta)

    def test_one_call_restores_network(self):
        torch.manual_seed(91)
        net = SharedCurve().eval()
        before = {n: p.detach().clone() for n, p in net.named_parameters()}
        image = torch.linspace(0.01, 0.4, 96).repeat(1, 3, 84, 1)
        calls = []
        handle = net.register_forward_hook(lambda *args: calls.append(True))
        try:
            out = enhance(net, image)
        finally:
            handle.remove()
        self.assertEqual(out.shape, image.shape)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(len(calls), 1)
        for n, p in net.named_parameters():
            self.assertTrue(torch.equal(p, before[n]))

    def test_failed_call_restores_network(self):
        net = SharedCurve().eval()
        before = net.e_conv7.point_conv.weight.clone()

        def fail(*args):
            raise RuntimeError("test failure")

        hook = net.e_conv7.register_forward_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                enhance(net, torch.ones(1, 3, 72, 72) * 0.21)
        finally:
            hook.remove()
        self.assertTrue(torch.equal(before, net.e_conv7.point_conv.weight))
