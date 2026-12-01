import numpy as np
import pandas as pd
import pytest

from senas.domain.errors import DatasetError
from senas.domain.landmarks import split_by_handedness
from senas.infrastructure.vision.mediapipe_adapter import hands_from_results
from senas.ml import datasets as D
from senas.ml.migration import MigrationReport, migrate_session_dir, parse_session_dir


def hands(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.2, 0.8, (n, 63)).astype(np.float32)


def test_static_roundtrip(tmp_path):
    df = D.static_frame(["A"] * 3, "u1", "s1", [1, 2, 3], hands(3))
    path = tmp_path / "s1.csv"
    D.append_rows(path, df, D.STATIC_COLUMNS)
    D.append_rows(path, df, D.STATIC_COLUMNS)
    ds = D.load_static([path])
    assert ds.X.shape == (6, 63) and ds.classes == ["A"]
    np.testing.assert_allclose(ds.X[:3], hands(3), rtol=1e-6)
    assert set(ds.users) == {"u1"}


def test_rejects_wrong_schema(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame(hands(2)).to_csv(path, index=False)
    with pytest.raises(DatasetError, match="esquema"):
        D.load_static([path])


def test_rejects_non_finite(tmp_path):
    df = D.static_frame(["A"] * 2, "u", "s", [1, 2], hands(2))
    df.loc[1, "lm3_y"] = np.nan
    path = tmp_path / "s.csv"
    df.to_csv(path, index=False)
    with pytest.raises(DatasetError, match="no finitos"):
        D.load_static([path])


def test_append_refuses_mixing_formats(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("label,0,1\nA,1,2\n")
    with pytest.raises(DatasetError):
        D.append_rows(path, D.static_frame(["A"], "u", "s", [1], hands(1)), D.STATIC_COLUMNS)


@pytest.mark.parametrize("bad", ["../x", "a b", "", "x/y"])
def test_identifier_validation(bad):
    with pytest.raises(DatasetError):
        D.validate_identifier(bad, "usuario")


def test_fingerprint_changes_with_content(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("1")
    h1 = D.fingerprint([p])
    p.write_text("2")
    assert D.fingerprint([p]) != h1


# ---- migración de formatos heredados
def _legacy_session(tmp_path, name, header):
    d = tmp_path / name
    d.mkdir()
    X = hands(4)
    X[3] = X[2]  # duplicado exacto
    df = pd.DataFrame(X, columns=header[1:])
    df.insert(0, "label", "B")
    df.to_csv(d / "B.csv", index=False)
    return d, X


def test_migrates_interleaved_data_despite_misleading_header(tmp_path):
    header = ["label"] + [f"x{i}" for i in range(21)] + [f"y{i}" for i in range(21)] + [f"z{i}" for i in range(21)]
    d, X = _legacy_session(tmp_path, "Ana_20251015_175353", header)
    report = MigrationReport("t")
    df = migrate_session_dir(d, report)
    assert list(df.columns) == D.STATIC_COLUMNS
    assert report.rows_out == 3 and report.rejected == {"duplicado exacto": 1}
    np.testing.assert_allclose(df[D.LANDMARK_COLUMNS].to_numpy(np.float32), X[:3], rtol=1e-6)
    assert (df.user_id == "Ana").all() and (df.session_id == d.name).all()


def test_undated_legacy_session_is_quarantined(tmp_path):
    d, _ = _legacy_session(tmp_path, "KarlaBueso", ["label"] + [str(i) for i in range(63)])
    with pytest.raises(DatasetError, match="cuarentena"):
        migrate_session_dir(d, MigrationReport("t"))
    assert parse_session_dir("KarlaBueso") is None


# ---- adaptador MediaPipe con dobles de prueba
class _LM:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z


class _List:
    def __init__(self, pts): self.landmark = [_LM(*p) for p in pts]


class _Cls:
    def __init__(self, label): self.label, self.score = label, 0.9


class _Hd:
    def __init__(self, label): self.classification = [_Cls(label)]


class _Res:
    def __init__(self, hands_, labels):
        self.multi_hand_landmarks = [_List(h) for h in hands_]
        self.multi_handedness = [_Hd(l) for l in labels]


def test_mediapipe_adapter_preserves_order_and_handedness():
    h = hands(2).reshape(2, 21, 3)
    obs = hands_from_results(_Res(h, ["Right", "Left"]))
    np.testing.assert_allclose(obs[0].points, h[0])
    left, right = split_by_handedness(obs)
    np.testing.assert_allclose(left.points, h[1])
    assert right.handedness == "Right"
    assert hands_from_results(type("R", (), {"multi_hand_landmarks": None})()) == []
