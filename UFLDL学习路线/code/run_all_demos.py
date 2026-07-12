"""快速运行所有纯 NumPy 示例。"""

import numpy as np

from autoencoder import SparseAutoencoder
from conv import conv2d, max_pool2d
from linear_models import LinearRegressionGD, LogisticRegressionGD, SoftmaxRegressionGD
from pca_whitening import PCAWhitening
from two_layer_net import TwoLayerNet, gradient_check


rng = np.random.default_rng(7)
x = rng.normal(size=(120, 2))

linear_y = 2*x[:, 0] - 3*x[:, 1] + 0.5
linear = LinearRegressionGD(epochs=500).fit(x, linear_y)
print("linear mse:", np.mean((linear.predict(x)-linear_y)**2))

binary_y = (x[:, 0]+x[:, 1] > 0).astype(int)
logistic = LogisticRegressionGD(epochs=800).fit(x, binary_y)
print("logistic accuracy:", np.mean(logistic.predict(x) == binary_y))

multi_y = np.argmax(np.column_stack((x[:,0], x[:,1], -x[:,0]-x[:,1])), axis=1)
softmax = SoftmaxRegressionGD(epochs=800).fit(x, multi_y)
print("softmax accuracy:", np.mean(softmax.predict(x) == multi_y))

tiny_net = TwoLayerNet(2, 3, 3)
print("gradient check max relative error:", gradient_check(tiny_net, x[:4], multi_y[:4]))

image = np.arange(25, dtype=float).reshape(1,1,5,5)
feature = conv2d(image, np.ones((1,1,3,3)))
print("conv/pool shapes:", feature.shape, max_pool2d(feature).shape)

pca = PCAWhitening(2).fit(x)
print("PCA-whiten covariance:\n", np.cov(pca.pca_whiten(x), rowvar=False))

pixels = rng.uniform(0.05, 0.95, (40, 6))
autoencoder = SparseAutoencoder(6, 3)
losses = autoencoder.fit(pixels, epochs=20, learning_rate=0.05, beta=0.05)
print("autoencoder loss:", losses[0], "->", losses[-1])

