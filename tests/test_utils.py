"""Phase 0 tests: reproducibility helpers."""
import numpy as np

from nn.utils import load_json, make_rng, save_json


def test_same_seed_same_numbers():
    a = make_rng(123).normal(size=1000)
    b = make_rng(123).normal(size=1000)
    np.testing.assert_array_equal(a, b)


def test_different_seed_different_numbers():
    a = make_rng(1).normal(size=1000)
    b = make_rng(2).normal(size=1000)
    assert not np.array_equal(a, b)


def test_generators_are_independent():
    # Drawing from one generator must not affect another with the same seed.
    g1, g2 = make_rng(7), make_rng(7)
    g1.normal(size=500)
    np.testing.assert_array_equal(make_rng(7).normal(size=10), g2.normal(size=10))


def test_json_roundtrip_with_numpy_types(tmp_path):
    obj = {"acc": np.float32(0.875), "hist": np.arange(3), "epoch": np.int64(5)}
    save_json(obj, "x.json", directory=str(tmp_path))
    back = load_json("x.json", directory=str(tmp_path))
    assert back == {"acc": 0.875, "hist": [0, 1, 2], "epoch": 5}
