import unittest

import torch

from online_memory import MemoryConfig, OnlineMemory, ring_context


def sample(score=.2, changed=False, device="cpu", side=5, dim=4):
    features = torch.zeros(1, side * side, dim, device=device)
    features[..., 0] = 1
    if changed:
        features[0, side * side // 2, :2] = torch.tensor([0., 1.], device=device)
    base = torch.tensor([1 - score, score], device=device).expand(1, side * side, 2)
    return features, base, base[..., 1]


def observe(memory, uid, *args):
    decision = memory.query(*sample(*args), str(uid))
    memory.commit(decision)
    return decision


class TestMemory(unittest.TestCase):
    def test_first_read_reset_and_stale_write(self):
        memory = OnlineMemory()
        x, base, src = sample()
        d = memory.query(x, base, src, "one")
        self.assertTrue(torch.equal(d.probabilities, base))
        self.assertEqual(len(memory.history), 0)
        other = memory.query(x, base, src, "two")
        memory.commit(d)
        with self.assertRaises(ValueError):
            memory.commit(other)
        memory.reset()
        self.assertFalse(observe(memory, "one").weight.any())

    def test_duplicate_not_a_vote(self):
        memory = OnlineMemory()
        observe(memory, 0)
        for _ in range(20):
            d = observe(memory, 0)
            self.assertTrue(d.duplicate)
        self.assertEqual(memory.step, 1)
        self.assertFalse(memory.history[0].trusted.any())

    def test_two_period_conflict_and_baseline(self):
        for mode in ("conflict", "normal_only"):
            memory = OnlineMemory(MemoryConfig(mode=mode))
            frames = [observe(memory, i, .95) for i in range(16)]
            self.assertFalse(frames[10].weight.any())
            if mode == "conflict":
                self.assertTrue(frames[-1].weight.gt(0).all())
                self.assertLess(frames[-1].probabilities[0, 12, 1].item(), .95)
                self.assertLessEqual(frames[-1].weight.max(), .5)
            else:
                self.assertFalse(frames[-1].weight.any())

    def test_isolated_change_and_persistent_fault(self):
        memory = OnlineMemory(MemoryConfig(window=16))
        for i in range(10):
            observe(memory, i)
        d = observe(memory, 10, .2, True)
        self.assertGreater(d.probabilities[0, 12, 1], .2)
        self.assertLess(d.probabilities[0, 11, 1], .2)
        self.assertTrue(d.blocked[12])
        for i in range(11, 42):
            d = observe(memory, i, .2, True)
            self.assertFalse(d.promote[12])
            self.assertTrue(d.blocked[12])
        self.assertEqual(len(memory.history), 16)
        self.assertFalse(observe(memory, 42).blocked[12])

    def test_normal_only_cannot_promote_source_alarm(self):
        m = OnlineMemory(MemoryConfig(mode="normal_only"))
        observe(m, 0, .9)
        for i in range(1, 6):
            observe(m, i, .1)
        self.assertFalse(m.history[0].trusted.any())
        self.assertTrue(m.history[-1].trusted.all())

    def test_count_and_zero_weight_controls(self):
        m = OnlineMemory(MemoryConfig(mode="count"))
        for i in range(9):
            d = observe(m, i)
        torch.testing.assert_close(d.weight, torch.full_like(d.weight, .375))
        disabled = OnlineMemory(MemoryConfig(max_weight=0))
        for i in range(9):
            d = observe(disabled, i)
            self.assertTrue(torch.equal(d.probabilities, sample()[1]))
        with self.assertRaises(ValueError):
            MemoryConfig(window=4)

    def test_unaligned_context_and_bad_input(self):
        memory = OnlineMemory()
        for i in range(8):
            observe(memory, i)
        x, base, src = sample()
        d = memory.query(-x, base, src, "new")
        self.assertTrue(torch.equal(d.probabilities, base))
        with self.assertRaises(ValueError):
            memory.query(x.expand(2, -1, -1), base, src, "bad")
        with self.assertRaises(ValueError):
            memory.query(x * float("nan"), base, src, "bad")

    def test_ring_ignores_center(self):
        self.assertTrue(torch.equal(ring_context(sample()[0][0])[12],
                                    ring_context(sample(.2, True)[0][0])[12]))

    def test_growth_and_prefix(self):
        def run(future):
            m = OnlineMemory()
            frames = [observe(m, i, .2, i > 8 and future) for i in range(14)]
            return torch.stack([d.weight for d in frames])
        a, b = run(False), run(True)
        self.assertTrue(torch.equal(a[:9], b[:9]))
        self.assertTrue((a[8] > a[4]).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_full_grid_cuda(self):
        m = OnlineMemory()
        for i in range(6):
            d = observe(m, i, .2, False, "cuda", 37, 768)
        self.assertTrue(d.weight.gt(0).all())
        torch.testing.assert_close(d.probabilities.sum(-1), torch.ones(1, 1369, device="cuda"))


if __name__ == "__main__":
    unittest.main()
