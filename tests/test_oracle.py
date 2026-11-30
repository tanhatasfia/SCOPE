import unittest
import numpy as np
from scope.oracle import encode, pack11, unpack11, product, linear

class OracleTests(unittest.TestCase):
    def test_every_count_pair_and_feasible_table(self):
        w = np.arange(1025)[:, None]
        x = np.arange(1025)[None, :]
        lo, hi = np.maximum(0,w+x-1024), np.minimum(w,x)
        a = (lo+hi)//2
        b, c, d = w-a, x-a, 1024-w-x+a
        self.assertTrue(np.all((a>=lo)&(a<=hi)))
        self.assertTrue(np.all((b>=0)&(c>=0)&(d>=0)))
        expected = 2*(a+d)/1024-1
        np.testing.assert_array_equal(product(w,x), expected)
        np.testing.assert_array_equal(product(w,x), product(x,w))
        self.assertTrue(np.all(np.abs(expected)<=1))

    def test_packing_cross_word_and_endpoints(self):
        rng = np.random.default_rng(1)
        n = rng.integers(0,1025,(3,256), dtype=np.int32)
        n[0,:4] = [0,1024,1,1023]
        words = pack11(n)
        self.assertEqual(words.nbytes, 3*256*11//8)
        np.testing.assert_array_equal(unpack11(words,256),n)

    def test_all_zero_groups(self):
        x = np.zeros((2,256),np.float32)
        n, s = encode(np.zeros((3,256),np.float32))
        y = linear(x, pack11(n), s, np.array([1,2,3],np.float32))
        np.testing.assert_array_equal(y, [[1,2,3],[1,2,3]])

    def test_midpoint_error_persists(self):
        # w=x=0.5 has n=768, a_mid=640, estimated product=0.5,
        # whereas exact normalized multiplication is 0.25.
        self.assertEqual(float(product(768,768)),0.5)
        self.assertNotEqual(float(product(768,768)),0.25)

    def test_paper_n8_example_independently(self):
        w=np.array([6,2,8]);x=np.array([6,8,6]);n=8
        a=(np.maximum(0,w+x-n)+np.minimum(w,x))//2
        p=2*(2*a+n-w-x)/n-1
        np.testing.assert_array_equal(p,[.5,-.5,.5])
        self.assertEqual(p.sum()*.25-.0625,.0625)

if __name__=='__main__': unittest.main()
