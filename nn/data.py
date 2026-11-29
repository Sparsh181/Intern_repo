"""Fashion-MNIST loading and preprocessing (Phase 1).

Pipeline:
    download .gz IDX files -> parse to uint8 arrays -> flatten to (N, 784)
    -> scale to [0, 1] float32 -> (optional) standardise with TRAIN stats
    -> split 60k train into 50k train / 10k validation (seeded)

The 10k official test set is never touched for model selection.
"""
import gzip
import hashlib
import os
import urllib.request
from dataclasses import dataclass

import numpy as np

from .utils import DEFAULT_SEED, PROJECT_ROOT, make_rng

DATA_DIR = os.path.join(PROJECT_ROOT, "data")

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
NUM_CLASSES = 10
NUM_FEATURES = 28 * 28

# Official file names and MD5 checksums from the Fashion-MNIST repository.
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310"),
}
MIRRORS = [
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
]


# --------------------------------------------------------------------------- #
# Download + parse
# --------------------------------------------------------------------------- #
def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(data_dir: str = DATA_DIR) -> None:
    """Download the four Fashion-MNIST files if missing, verifying MD5."""
    os.makedirs(data_dir, exist_ok=True)
    for fname, md5 in FILES.values():
        path = os.path.join(data_dir, fname)
        if os.path.exists(path) and _md5(path) == md5:
            continue
        last_err = None
        for mirror in MIRRORS:
            try:
                print(f"Downloading {fname} from {mirror} ...")
                urllib.request.urlretrieve(mirror + fname, path)
                if _md5(path) != md5:
                    raise IOError(f"MD5 mismatch for {fname}")
                break
            except Exception as err:  # try the next mirror
                last_err = err
                if os.path.exists(path):
                    os.remove(path)
        else:
            raise RuntimeError(f"Could not download {fname}: {last_err}")


def parse_idx(path: str) -> np.ndarray:
    """Parse a gzipped IDX file into a uint8 NumPy array.

    IDX header: 2 zero bytes, 1 dtype byte (0x08 = uint8), 1 byte with the
    number of dimensions, then one big-endian int32 per dimension.
    """
    with gzip.open(path, "rb") as fh:
        raw = fh.read()
    if raw[0] != 0 or raw[1] != 0 or raw[2] != 0x08:
        raise ValueError(f"{path}: not a uint8 IDX file")
    ndim = raw[3]
    shape = tuple(np.frombuffer(raw, dtype=">i4", count=ndim, offset=4))
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    return data.reshape(shape)


def load_raw(data_dir: str = DATA_DIR):
    """Return (X_train, y_train, X_test, y_test) as raw uint8 arrays."""
    download(data_dir)
    arr = {k: parse_idx(os.path.join(data_dir, f)) for k, (f, _) in FILES.items()}
    return arr["train_images"], arr["train_labels"], arr["test_images"], arr["test_labels"]


# --------------------------------------------------------------------------- #
# Preprocess + split
# --------------------------------------------------------------------------- #
@dataclass
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    mean: np.ndarray | None = None  # per-pixel train mean (if standardised)
    std: np.ndarray | None = None


def train_val_split(X, y, val_size: int, rng: np.random.Generator):
    """Random, disjoint split of (X, y) into train and validation parts."""
    idx = rng.permutation(len(X))
    val_idx, train_idx = idx[:val_size], idx[val_size:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def load_fashion_mnist(
    val_size: int = 10_000,
    standardize: bool = False,
    seed: int = DEFAULT_SEED,
    data_dir: str = DATA_DIR,
    dtype=np.float32,
) -> Dataset:
    """Load Fashion-MNIST as flattened, scaled arrays with a seeded val split.

    Images become shape (N, 784) with values in [0, 1]. With
    ``standardize=True`` each pixel is shifted/scaled by the mean/std of the
    *training split only* (no leakage from validation or test).
    """
    Xtr, ytr, Xte, yte = load_raw(data_dir)
    Xtr = Xtr.reshape(len(Xtr), -1).astype(dtype) / 255.0
    Xte = Xte.reshape(len(Xte), -1).astype(dtype) / 255.0
    ytr, yte = ytr.astype(np.int64), yte.astype(np.int64)

    Xtr, ytr, Xva, yva = train_val_split(Xtr, ytr, val_size, make_rng(seed))

    mean = std = None
    if standardize:
        mean = Xtr.mean(axis=0)
        std = Xtr.std(axis=0) + 1e-8  # border pixels are ~constant
        Xtr, Xva, Xte = [((X - mean) / std).astype(dtype) for X in (Xtr, Xva, Xte)]

    return Dataset(Xtr, ytr, Xva, yva, Xte, yte, mean, std)


# --------------------------------------------------------------------------- #
# Helpers used by training
# --------------------------------------------------------------------------- #
def one_hot(y: np.ndarray, num_classes: int = NUM_CLASSES, dtype=np.float32) -> np.ndarray:
    """Integer labels (N,) -> one-hot matrix (N, num_classes)."""
    out = np.zeros((len(y), num_classes), dtype=dtype)
    out[np.arange(len(y)), y] = 1
    return out


def batch_iterator(X, y, batch_size: int, rng: np.random.Generator | None = None, shuffle: bool = True):
    """Yield (X_batch, y_batch) covering every sample exactly once per call.

    The last batch may be smaller than ``batch_size``. Shuffling needs ``rng``
    so the order is reproducible.
    """
    n = len(X)
    if shuffle:
        if rng is None:
            raise ValueError("shuffle=True needs an explicit rng for reproducibility")
        idx = rng.permutation(n)
    else:
        idx = np.arange(n)
    for start in range(0, n, batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y[b]
