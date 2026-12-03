import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
import keras

from src.train import focal_loss

Y = [[1.0], [0.0], [1.0], [0.0]]


def _grad(fn, p):
    y, p = tf.constant(Y, dtype="float32"), tf.constant(p, dtype="float32")
    with tf.GradientTape() as tape:
        tape.watch(p)
        loss = tf.reduce_sum(fn(y, p))
    return tape.gradient(loss, p).numpy()


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("alpha", [None, 0.25, 0.9])
def test_gradiente_finito_con_predicciones_saturadas(gamma, alpha):
    g = _grad(focal_loss(gamma, alpha), [[1.0], [0.0], [0.9], [0.2]])   # dos saturadas exactas
    assert np.isfinite(g).all()


@pytest.mark.parametrize("gamma,alpha", [(2.0, None), (1.0, 0.75), (3.0, 0.25)])
def test_equivale_a_keras_en_puntos_normales(gamma, alpha):
    y = tf.constant(Y, dtype="float32")
    p = tf.constant([[0.7], [0.1], [0.05], [0.6]], dtype="float32")
    k = keras.losses.binary_focal_crossentropy(y, p, gamma=gamma, alpha=alpha or 0.25,
                                               apply_class_balancing=alpha is not None)
    np.testing.assert_allclose(np.asarray(focal_loss(gamma, alpha)(y, p)), np.asarray(k), rtol=1e-5)