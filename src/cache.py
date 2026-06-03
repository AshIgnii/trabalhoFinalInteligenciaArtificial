import hashlib
from pathlib import Path

import joblib
import numpy as np

CACHE_DIR = Path("cache")
CACHE_FILE = CACHE_DIR / "models.pkl"


def compute_dataset_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cache() -> dict | None:
    if not CACHE_FILE.exists():
        return None
    return joblib.load(CACHE_FILE)


def save_cache(dataset_hash: str, data: dict[str, np.ndarray]) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    joblib.dump({"hash": dataset_hash, **data}, CACHE_FILE)


def is_cache_valid(dataset_hash: str) -> bool:
    cache = load_cache()
    return cache is not None and cache.get("hash") == dataset_hash