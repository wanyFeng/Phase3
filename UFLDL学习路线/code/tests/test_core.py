import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from conv import conv2d, max_pool2d
from linear_models import LogisticRegressionGD, SoftmaxRegressionGD, softmax
from pca_whitening import PCAWhitening
from two_layer_net import TwoLayerNet, gradient_check


class CoreTests(unittest.TestCase):
    def test_softmax_is_stable_and_normalized(self):
        probabilities = softmax(np.array([[10000.0, 10001.0, 9999.0]]))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)

    def test_linear_classifiers_learn(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(150, 2))
        binary = (x[:,0]-x[:,1] > 0).astype(int)
        self.assertGreater(np.mean(LogisticRegressionGD(epochs=500).fit(x,binary).predict(x)==binary), .95)
        multi = np.argmax(np.c_[x[:,0],x[:,1],-x[:,0]-x[:,1]], axis=1)
        self.assertGreater(np.mean(SoftmaxRegressionGD(epochs=600).fit(x,multi).predict(x)==multi), .9)

    def test_two_layer_gradient(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(5,3))
        y = np.array([0,1,2,1,0])
        self.assertLess(gradient_check(TwoLayerNet(3,4,3), x, y), 1e-5)

    def test_convolution_and_pooling(self):
        x = np.arange(16).reshape(1,1,4,4)
        out = conv2d(x, np.ones((1,1,2,2)))
        self.assertEqual(out.shape, (1,1,3,3))
        self.assertEqual(out[0,0,0,0], 10)
        self.assertEqual(max_pool2d(x)[0,0,0,0], 5)

    def test_whitening_covariance(self):
        rng = np.random.default_rng(3)
        x = rng.multivariate_normal([0,0], [[4,1.5],[1.5,1]], size=1000)
        whitened = PCAWhitening(epsilon=1e-10).fit(x).pca_whiten(x)
        np.testing.assert_allclose(np.cov(whitened,rowvar=False), np.eye(2), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
