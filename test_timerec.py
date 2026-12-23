import unittest

import numpy as np
import torch

from benchmark import encode, evaluate, quality
from data import Events
from model import NextBasket


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([
            [2, 3, 5, 900], [1, 1, 3, 100], [1, 2, 1, 100],
            [1, 3, 4, 900], [1, 4, 3, 901], [2, 4, 1, 902],
            [2, 1, 2, 950], [2, 9, 2, 980],
        ])
        self.e = Events(self.rows, cuts=[910, 940])

    def test_simultaneous(self):
        np.testing.assert_array_equal(self.e.basket(0), [1,2])
        np.testing.assert_array_equal(self.e.history(np.array([1,3]),0,3),
                                      [[0,0,1],[0,0,0]])

    def test_strict_boundary(self):
        ids = np.array([2,4,5])
        np.testing.assert_array_equal(self.e.history(ids,900,2),
                                      [[0,1],[0,0],[0,0]])
        np.testing.assert_array_equal(self.e.history(ids,0,2),
                                      [[1,2],[0,4],[4,5]])

    def test_future(self):
        newer = Events(np.vstack([self.rows,[2,7,4,990]]),cuts=[910,940])
        np.testing.assert_array_equal(newer.catalog,self.e.catalog)
        np.testing.assert_array_equal(newer.history(np.arange(7),0,3),
                                      self.e.history(np.arange(7),0,3))
        self.assertEqual(self.e.known[-1],0)

    def test_metrics(self):
        y = quality(np.array([[2,1,3],[3,5,1]]),np.array([[1,2],[2,1]]))
        np.testing.assert_allclose(y,[[1,1],[.5/(1+1/np.log2(3)),.5]])

    def test_fallback(self):
        net = NextBasket(5,3,True)
        h = np.zeros((1,3),dtype=int)
        t = np.array([5])
        np.testing.assert_allclose(evaluate(net,self.e,t,h),evaluate(None,self.e,t,h))

    def test_decay_and_backward(self):
        torch.manual_seed(7)
        net = NextBasket(5,3,True)
        h = self.e.history(np.array([2,3,5]),0,3)
        scores = encode(net,self.e,h)
        self.assertTrue(torch.isfinite(scores).all())
        scores.sum().backward()
        self.assertGreater(net.raw_decay.grad.abs().sum().item(),0)
        net.raw_decay.data.fill_(-float('inf'))
        zero = encode(net,self.e,h)
        net.temporal = False
        torch.testing.assert_close(zero,encode(net,self.e,h),rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
