import numpy as np
import pytest

from senas.domain import features as F
from senas.domain.errors import FeatureError


def random_hand(rng, n=None):
    shape = (21, 3) if n is None else (n, 21, 3)
    pts = rng.uniform(0.2, 0.8, size=shape).astype(np.float32)
    pts[..., 2] = rng.normal(0, 0.05, size=shape[:-1])
    return pts


def test_raw_features_are_interleaved_xyz():
    pts = np.arange(63, dtype=np.float32).reshape(21, 3)
    vec = F.hand_features(pts, F.HAND_RAW_V1)
    assert vec.shape == (63,)
    assert np.array_equal(vec[:6], [0, 1, 2, 3, 4, 5])  # x0,y0,z0,x1,...


def test_norm_invariant_to_translation_and_scale():
    rng = np.random.default_rng(0)
    pts = random_hand(rng)
    base = F.hand_features(pts, F.HAND_NORM_V1)
    moved = pts.copy()
    moved[:, :2] = (pts[:, :2] - 0.5) * 1.7 + np.array([0.3, -0.1])
    moved[:, 2] = pts[:, 2] * 1.7
    np.testing.assert_allclose(F.hand_features(moved, F.HAND_NORM_V1), base, atol=1e-5)


def test_norm_wrist_at_origin_and_unit_scale():
    vec = F.hand_features(random_hand(np.random.default_rng(1)), F.HAND_NORM_V1).reshape(21, 3)
    np.testing.assert_allclose(vec[0], 0, atol=1e-7)
    assert np.linalg.norm(vec[9, :2]) == pytest.approx(1.0, abs=1e-5)


def test_single_and_batch_are_identical():
    rng = np.random.default_rng(2)
    batch = random_hand(rng, 5)
    for version in (F.HAND_RAW_V1, F.HAND_NORM_V1):
        b = F.static_features(batch.reshape(5, 63), version)
        for i in range(5):
            np.testing.assert_array_equal(F.hand_features(batch[i], version), b[i])


def test_matches_audit_baseline_normalization():
    """La normalización es la misma que midió la auditoría (docs/baseline.py)."""
    rng = np.random.default_rng(3)
    X = random_hand(rng, 7).reshape(7, 63)
    P = X.reshape(-1, 21, 3).copy(); P -= P[:, :1, :]
    s = np.linalg.norm(P[:, 9, :2], axis=1, keepdims=True) + 1e-6
    ref = (P / s[:, :, None]).reshape(7, -1)
    np.testing.assert_allclose(F.static_features(X, F.HAND_NORM_V1), ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("bad", [np.zeros((20, 3)), np.zeros(62), np.full((21, 3), np.nan)])
def test_invalid_hands_raise(bad):
    with pytest.raises(FeatureError):
        F.hand_features(bad, F.HAND_RAW_V1)


def test_degenerate_hand_raises_for_norm():
    with pytest.raises(FeatureError, match="degenerad"):
        F.hand_features(np.ones((21, 3)), F.HAND_NORM_V1)


def test_unknown_version_raises():
    with pytest.raises(FeatureError):
        F.static_features(np.zeros((1, 63)), "hand-v999")


# ---- regresión contra la implementación heredada de recolectar_dinamico.py
def _legacy_frame144(left, right, torso):
    EPS = 1e-6
    lv = left.reshape(-1) if left is not None else np.zeros(63, np.float32)
    rv = right.reshape(-1) if right is not None else np.zeros(63, np.float32)
    lw = lv[0:3] if left is not None else None
    rw = rv[0:3] if right is not None else None
    if torso is None:
        tv, c, sd = np.zeros(12, np.float32), np.zeros(3, np.float32), 0.0
    else:
        tv = torso.reshape(-1); c = torso.mean(axis=0); sd = float(np.linalg.norm(torso[1] - torso[0]))

    def rel(w):
        if w is None or sd <= EPS:
            return np.zeros(3, np.float32)
        return (w - c) / (sd + EPS)
    return np.concatenate([lv, rv, tv, np.concatenate([rel(lw), rel(rw)])]), sd > EPS


@pytest.mark.parametrize("has_l,has_r,has_t", [(1, 1, 1), (1, 0, 1), (0, 1, 1), (1, 1, 0), (0, 0, 0)])
def test_frame_features_matches_legacy(has_l, has_r, has_t):
    rng = np.random.default_rng(4)
    l = random_hand(rng) if has_l else None
    r = random_hand(rng) if has_r else None
    t = rng.uniform(0.1, 0.9, (4, 3)).astype(np.float32) if has_t else None
    got, ok = F.frame_features(l, r, t)
    ref, ref_ok = _legacy_frame144(l, r, t)
    assert got.shape == (F.FRAME_DIM,)
    np.testing.assert_allclose(got, ref, atol=1e-6)
    assert ok == ref_ok


def test_sequence_features_rejects_wrong_length():
    with pytest.raises(FeatureError):
        F.sequence_features(np.zeros((44, 144)))
    assert F.sequence_features(np.zeros((45, 144))).shape == (6480,)
