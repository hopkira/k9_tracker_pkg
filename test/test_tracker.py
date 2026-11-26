import math
import unittest
import numpy as np
from k9_tracker_pkg.acquisition import Parser, Blocks, IDS
from k9_tracker_pkg.solver import solve


class AcquisitionTests(unittest.TestCase):
    def test_multiline_and_peer(self):
        p = Parser()
        self.assertEqual(p.feed('SESSION_INFO_NTF: {session_handle=1, sequence_number=2, block_index=42, n_measurements=1'), [])
        self.assertEqual(p.feed('[mac_address=0x0000, status="SUCCESS", distance[cm]=235]'), [(42, 2.35)])
        p.feed('}')
        self.assertEqual(p.feed('[mac_address=0x0000, status="SUCCESS", distance[cm]=10]'), [])
        self.assertEqual(p.feed('SESSION_INFO_NTF: {block_index=43 [mac_address=0x1234, status="SUCCESS", distance[cm]=100]}'), [])

    def test_failure(self):
        p = Parser()
        out = p.feed('SESSION_INFO_NTF: {block_index=3 [mac_address=0x0000, status="RX_TIMEOUT"]}')
        self.assertTrue(math.isnan(out[0][1]))

    def test_complete_and_duplicate(self):
        b = Blocks()
        for i, name in enumerate(IDS):
            out = b.add(name, 1, 1.+i, i*.01, 'stamp')
        self.assertEqual(out[0][3][IDS[-1]], 5.)
        self.assertEqual(b.add(IDS[0], 1, 99., .2, 'stamp'), [])

    def test_partial_and_late(self):
        b = Blocks()
        for name in IDS[:3]:
            b.add(name, 10, 1., 0., 'stamp')
        out = b.flush(.36)
        self.assertEqual(len(out[0][3]), 3)
        self.assertEqual(b.add(IDS[3], 10, 9., .4, 'later'), [])

    def test_no_cross_block_reuse(self):
        b = Blocks()
        b.add(IDS[0], 10, 1., 0., 'stamp')
        b.add(IDS[1], 11, 2., .1, 'stamp')
        out = b.flush(.5)
        self.assertEqual(set(out[0][3]), {IDS[0]})
        self.assertEqual(set(out[1][3]), {IDS[1]})

    def test_reset_discards_pending(self):
        b = Blocks()
        b.add(IDS[0], 100, 1., 0., 'stamp')
        b.add(IDS[0], 1, 2., .1, 'stamp')
        self.assertEqual(b.epoch, 1)
        self.assertEqual(b.flush(.5), [])

    def test_skew(self):
        b = Blocks(timeout=.5, skew=.1)
        b.add(IDS[0], 1, 1., 0., 'stamp')
        b.add(IDS[1], 1, 2., .2, 'stamp')
        self.assertEqual(set(b.flush(.6)[0][3]), {IDS[0]})


class SolverTests(unittest.TestCase):
    def setUp(self):
        # Synthetic geometry for tests only, NOT K9's mounting coordinates.
        self.a = np.array([[.39,-.05,.59],[.22,-.20,.18],[.22,.20,.18],[-.44,-.20,.48],[-.44,.20,.48]])

    def ranges(self, xy):
        return np.linalg.norm(self.a-np.array([*xy,.65]),axis=1)

    def test_exact_all_quadrants(self):
        for xy in [(1.,1.),(1.,-1.),(-1.,1.),(-1.,-1.),(0.,2.),(0.,-2.)]:
            fix, why = solve(self.a, self.ranges(xy))
            self.assertIsNotNone(fix, why)
            np.testing.assert_allclose(fix.position, [*xy,.65], atol=1e-5)
            self.assertEqual(fix.inliers.sum(), 5)

    def test_biased_responder(self):
        r = self.ranges((1.,1.));r[3] += .8
        fix, why = solve(self.a, r)
        self.assertIsNotNone(fix, why)
        np.testing.assert_allclose(fix.position, [1.,1.,.65], atol=.03)
        self.assertFalse(fix.inliers[3])

    def test_small_noise(self):
        r = self.ranges((1.,-1.))+np.array([.01,-.01,.005,.003,-.004])
        fix, why = solve(self.a, r)
        self.assertIsNotNone(fix, why)
        self.assertLess(np.linalg.norm(fix.position[:2]-[1.,-1.]), .12)

    def test_three_and_four(self):
        for idx in [[0,1,4],[0,1,2,4]]:
            fix, why = solve(self.a[idx], self.ranges((1.,1.))[idx])
            self.assertIsNotNone(fix, why)
            np.testing.assert_allclose(fix.position, [1.,1.,.65], atol=1e-5)
            self.assertEqual(fix.status, 'degraded' if len(idx)==3 else 'ok')

    def test_insufficient_or_invalid(self):
        self.assertIsNone(solve(self.a[:2], [1.,2.])[0])
        self.assertIsNone(solve(self.a, [1.,2.,3.,4.,math.nan])[0])
        self.assertIsNone(solve(self.a, [1.,2.,3.,4.,-1.])[0])

    def test_collinear_rejected(self):
        a=self.a.copy();a[:,1]=0
        self.assertEqual(solve(a, np.ones(5))[1], 'collinear_anchors')

    def test_mirrored_ambiguity_rejected(self):
        a = self.a.copy(); a[:,1] *= .001
        r = np.linalg.norm(a-[0.,2.,.65],axis=1)
        self.assertEqual(solve(a,r)[1], 'ambiguous')

    def test_weak_geometry_rejected(self):
        self.assertEqual(solve(self.a, self.ranges((1.,1.)), max_condition=1.)[1], 'weak_geometry')

    def test_inconsistent_ranges(self):
        self.assertIsNone(solve(self.a, [1.,5.,9.,13.,17.])[0])


if __name__ == '__main__':
    unittest.main()
