import json

import numpy as np
import pytest

from senas.domain.errors import ModelCompatibilityError
from senas.domain.features import HAND_NORM_V1
from senas.ml import registry
from senas.ml.evaluation import classification_metrics, leave_one_group_out
from senas.ml.models import MLPClassifier, Standardizer
from senas.ml.nn import functional as Fn
from senas.ml.nn.network import MLP
from senas.ml.nn.optimizers import SGD, Adam
from senas.ml.nn.training import TrainConfig


def total_loss(net, X, y, wd):
    loss, _ = Fn.cross_entropy(net.forward(X), y)
    return loss + net.l2_penalty(wd)[0]


@pytest.mark.parametrize("wd", [0.0, 1e-2])
def test_gradient_check(wd):
    rng = np.random.default_rng(0)
    net = MLP([7, 6, 5, 4], dropout=0.0, seed=1)
    X = rng.normal(size=(9, 7)); y = rng.integers(0, 4, 9)
    _, dlog = Fn.cross_entropy(net.forward(X, training=True), y)
    grads = net.backward(dlog)
    l2g = net.l2_penalty(wd)[1]
    grads = [g if r is None else g + r for g, r in zip(grads, l2g)]
    h = 1e-6
    for p, g in zip(net.params, grads):
        num = np.zeros_like(p)
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + h; lp = total_loss(net, X, y, wd)
            p[idx] = old - h; lm = total_loss(net, X, y, wd)
            p[idx] = old
            num[idx] = (lp - lm) / (2 * h)
        rel = np.linalg.norm(num - g) / max(np.linalg.norm(num) + np.linalg.norm(g), 1e-12)
        assert rel < 1e-6, rel


def test_softmax_stable_with_large_logits():
    p = Fn.softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert np.all(np.isfinite(p)) and p.sum() == pytest.approx(1.0)
    loss, g = Fn.cross_entropy(np.array([[1e4, -1e4]]), np.array([1]))
    assert np.isfinite(loss) and np.all(np.isfinite(g))


def test_initial_loss_close_to_ln_k():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 63)); y = rng.integers(0, 24, 2000)
    net = MLP([63, 128, 64, 24], seed=0)
    net.params[-2] *= 0.01  # salida casi uniforme
    loss, _ = Fn.cross_entropy(net.forward(X), y)
    assert loss == pytest.approx(np.log(24), rel=0.05)


def test_he_init_variance():
    W = Fn.he_normal(np.random.default_rng(0), 400, 300)
    assert W.var() == pytest.approx(2 / 400, rel=0.05)


def test_dropout_inverted_preserves_expectation():
    net = MLP([10, 2000, 2], dropout=0.5, seed=0)
    X = np.ones((1, 10))
    net.forward(X, training=True)
    A, Z, mask = net._cache[0]
    assert set(np.unique(mask)) <= {0.0, 2.0} and mask.mean() == pytest.approx(1.0, abs=0.1)
    net.forward(X)  # en inferencia no hay caché ni dropout
    assert net._cache is None


@pytest.mark.parametrize("opt_cls", [Adam, SGD])
def test_optimizers_minimize_quadratic(opt_cls):
    p = [np.array([3.0, -2.0])]
    opt = opt_cls(p, lr=0.1)
    for _ in range(500):
        opt.step([2 * p[0]])
    np.testing.assert_allclose(p[0], 0, atol=1e-2)


def test_overfits_small_batch():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 63)); y = rng.integers(0, 5, 100)  # etiquetas aleatorias
    from senas.ml.nn.training import train
    net, hist = train(X, y, 5, TrainConfig(dropout=0.0, weight_decay=0.0, max_epochs=200, lr=3e-3))
    assert hist.train_acc[-1] == 1.0  # capacidad suficiente para memorizar 100 muestras
    assert hist.train_loss[-1] < 0.05


def separable(seed=0, n=600, k=4):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=4, size=(k, 63))
    y = rng.integers(0, k, n)
    X = centers[y] + rng.normal(size=(n, 63))
    return X, np.array([f"L{c}" for c in y]), np.array([f"u{i % 4}" for i in range(n)])


def test_deterministic_with_seed():
    X, y, g = separable()
    cfg = TrainConfig(max_epochs=5)
    a = MLPClassifier(cfg).fit(X, y, g).predict_proba(X)
    b = MLPClassifier(cfg).fit(X, y, g).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_early_stopping_restores_best():
    X, y, g = separable()
    clf = MLPClassifier(TrainConfig(max_epochs=60, patience=3)).fit(X, y, g)
    h = clf.history
    assert h.best_epoch == int(np.argmin(h.val_loss))
    assert len(h.val_loss) <= h.best_epoch + 1 + 3


def test_standardizer_fit_only_on_given_rows():
    X = np.array([[0.0, 5.0], [2.0, 5.0]])
    s = Standardizer.fit(X)
    np.testing.assert_allclose(s.transform(X), [[-1, 0], [1, 0]])


def test_save_load_roundtrip_and_no_pickle(tmp_path):
    X, y, g = separable()
    clf = MLPClassifier(TrainConfig(max_epochs=3)).fit(X, y, g)
    d = registry.save_model(clf, tmp_path / "m1", HAND_NORM_V1, task="static", metrics={"x": 1})
    with np.load(d / "weights.npz", allow_pickle=False) as data:
        assert all(data[k].dtype != object for k in data.files)
    loaded, meta = registry.load_model(d, expected_feature_version=HAND_NORM_V1, expected_task="static")
    np.testing.assert_allclose(loaded.predict_proba(X), clf.predict_proba(X), rtol=1e-12)
    assert meta["classes"] == clf.classes and meta["metrics"] == {"x": 1}
    assert registry.list_models(tmp_path)[0]["name"] == "m1"


def test_load_rejects_incompatible(tmp_path):
    X, y, g = separable()
    clf = MLPClassifier(TrainConfig(max_epochs=1)).fit(X, y, g)
    d = registry.save_model(clf, tmp_path / "m", HAND_NORM_V1, task="static")
    with pytest.raises(ModelCompatibilityError):
        registry.load_model(d, expected_feature_version="hand-raw-v1")
    with pytest.raises(ModelCompatibilityError):
        registry.load_model(d, expected_task="sequence")
    meta = json.loads((d / "meta.json").read_text())
    meta["classes"] = meta["classes"][:-1]
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ModelCompatibilityError):
        registry.load_model(d)


@pytest.mark.parametrize("name", ["../x", "a/b", "", "m.pkl"])
def test_model_name_validation(name):
    with pytest.raises(ModelCompatibilityError):
        registry.validate_model_name(name)


def test_metrics_match_definition():
    m = classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert m["accuracy"] == 0.75
    assert m["per_class"]["a"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3), "support": 2}
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]


def test_louo_never_trains_on_test_group():
    X, y, g = separable()
    seen = []

    class Spy:
        def fit(self, X_, y_, g_):
            seen.append(set(g_.tolist())); return self

        def predict(self, X_):
            return np.full(len(X_), "L0")

    res = leave_one_group_out(Spy, X, y, g)
    assert len(seen) == 4
    for held_out, train_groups in zip(sorted(set(g.tolist())), seen):
        assert held_out not in train_groups
    assert set(res["per_group"]) == set(g.tolist())
