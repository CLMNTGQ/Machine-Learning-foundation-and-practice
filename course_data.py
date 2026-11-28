"""Versioned dataset loaders for Machine Learning: Foundations and Practice.

Requires NumPy and pandas. Files are fetched from public, immutable Hugging
Face revisions and verified against SHA-256 before parsing. Downloads are
cached in memory for the current Python session. DATASET_MANIFEST records
provenance, source documentation, license labels, and the expected schema.

California Housing, Wine Recognition, and Adult Census are accessed in the
course through scikit-learn's fetch_california_housing, load_wine, and
fetch_openml("adult", version=2), respectively.
"""

from __future__ import annotations

import json
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

__all__ = ["DATASET_MANIFEST", "load_titanic", "load_finbench_cf1"]

_TITANIC_REVISION = "8d2e7341082841e69c0d18a43267d8fc2406d2bc"
_FINBENCH_REVISION = "9d3fff2105757be7f6f21e76925da804a66e3857"
_TITANIC_COLUMNS = (
    "has_survived", "passenger_class", "surname", "name", "sex", "age",
    "sibsp", "parch", "ticket", "fare", "cabin", "embarked",
)
_TITANIC_RENAME = {"has_survived": "survived", "passenger_class": "pclass"}
_FINBENCH_DATES = ("activated_date", "last_payment_date")
_FINBENCH_FEATURES = (
    "balance", "balance_frequency", "purchases", "one-off_purchases",
    "installments_purchases", "cash_advance", "purchases_frequency",
    "one-off_purchases_frequency", "purchases_installments_frequency",
    "cash_advance_frequency", "number_of_cash_advance_transactions",
    "number_of_purchases_transactions", "credit_limit", "payments",
    "minimum_payments", "prc_full_payment", "tenure",
)
_FINBENCH_FILES = {
    "train": (
        5352, 36,
        "f94174dde588519651f616228e6c83d4ae5d61435eb0c4010408203e09f02264",
        "dfe105dffb48dbe425c198e6b21056ec861fecdffb1dc8b6d4ead901b4802c81",
    ),
    "validation": (
        595, 9,
        "3677ba5737fb42cbce95f04e961240851bc8adaf9be9da288200275a92de9c0d",
        "10305d16f79d5d37459b8a0d4592fcb1686cde7ee6aa1c965f9321ad3527e22e",
    ),
    "test": (
        2550, 23,
        "34e6ac7d3c52f2b9877008a880c8f31ac0843f88ceb2ab1dc21decfa9e70d157",
        "bfbd2f515636dcc89e264f9de3493c34a599ec40cf82290c0e8134d1929c70c7",
    ),
}

DATASET_MANIFEST = {
    "titanic": {
        "repository": "mstz/titanic",
        "configuration": "survival",
        "split": "train",
        "revision": _TITANIC_REVISION,
        "documentation": f"https://huggingface.co/datasets/mstz/titanic/blob/{_TITANIC_REVISION}/README.md",
        "license": "cc",
        "license_note": "The source card uses the generic 'cc' label without a specific variant.",
        "rows": 891,
        "target": {"name": "survived", "encoding": {0: "died", 1: "survived"}},
        "source_columns": _TITANIC_COLUMNS,
        "columns": tuple(_TITANIC_RENAME.get(name, name) for name in _TITANIC_COLUMNS),
    },
    "finbench_cf1": {
        "repository": "yuweiyin/FinBench",
        "configuration": "cf1",
        "revision": _FINBENCH_REVISION,
        "documentation": f"https://huggingface.co/datasets/yuweiyin/FinBench/blob/{_FINBENCH_REVISION}/README.md",
        "license": "CC-BY-NC-4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
        "license_note": "Attribute FinBench and comply with the noncommercial license.",
        "target": {"name": "y", "encoding": {0: "legitimate", 1: "fraud"}},
        "source_columns": _FINBENCH_DATES + _FINBENCH_FEATURES,
        "feature_names": _FINBENCH_FEATURES,
        "date_columns": _FINBENCH_DATES,
        "entity_id_columns": (),
        "split_note": (
            "The published files expose account activation and last payment dates. "
            "They provide no entity identifier, transaction timestamp, or prediction "
            "cutoff. The published splits do not establish temporal or group isolation."
        ),
        "splits": {
            name: {"rows": rows, "positives": positives, "prevalence": positives / rows}
            for name, (rows, positives, _, _) in _FINBENCH_FILES.items()
        },
    },
}


@lru_cache(maxsize=None)
def _download(repository: str, revision: str, path: str, digest: str) -> bytes:
    url = f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{path}"
    try:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    except (URLError, TimeoutError) as exc:
        raise OSError(f"Could not download {repository}/{path} at {revision}: {exc}") from exc
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {repository}/{path} at {revision}")
    return data


def load_titanic() -> pd.DataFrame:
    """Return the 891-row Titanic training frame with normalized course columns."""
    raw = _download(
        "mstz/titanic", _TITANIC_REVISION, "titanic.csv",
        "517019382ae8d7a0866885b47f1dbe630f040d91efe7128f46b4e2e2a1cffaa6",
    )
    frame = pd.read_csv(
        BytesIO(raw),
        na_values={"age": ["?"], "cabin": ["''"], "embarked": ["''"]},
        dtype={"age": float, "fare": float, "sex": object, "embarked": object},
    )
    if tuple(frame.columns) != _TITANIC_COLUMNS or len(frame) != 891:
        raise ValueError("Unexpected Titanic source schema or training row count")
    frame = frame.rename(columns=_TITANIC_RENAME)
    if frame["survived"].value_counts().to_dict() != {0: 549, 1: 342}:
        raise ValueError("Unexpected Titanic survival encoding or class counts")
    return frame


def _finbench_download(name: str, digest: str) -> bytes:
    return _download("yuweiyin/FinBench", _FINBENCH_REVISION, f"data/cf1/{name}", digest)


def _finbench_features(split: str) -> tuple[np.ndarray, pd.DataFrame]:
    rows, _, digest, _ = _FINBENCH_FILES[split]
    source_split = "val" if split == "validation" else split
    raw = _finbench_download(f"X_{source_split}_unscale.npy", digest)
    # These publisher arrays use an object dtype. Only the exact bytes checked
    # against the hard-coded SHA-256 above may reach the pickle decoder.
    encoded = np.load(BytesIO(raw), allow_pickle=True)
    schema = json.loads(_finbench_download(
        "stat_dict.json", "f30d64a5b50a8d1ba88803e2bf69480b9c2a4881d8911d1359e5ff6a5939d5d6",
    ))
    columns = _FINBENCH_DATES + _FINBENCH_FEATURES
    if (
        encoded.shape != (rows, len(columns))
        or tuple(schema["col_name"]) != columns
        or schema["cat_idx"] != [0, 1]
        or schema["num_idx"] != list(range(2, len(columns)))
        or schema["num_classes"] != 2
    ):
        raise ValueError(f"Unexpected FinBench CF1 {split} schema or row count")

    features = encoded[:, 2:].astype(np.float64)
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite FinBench CF1 {split} features")

    dates = {}
    for col, name in enumerate(_FINBENCH_DATES):
        codes = encoded[:, col].astype(np.intp)
        values = schema["cat_str"][col]
        if not np.array_equal(codes, encoded[:, col]) or (
            (codes < 0) | (codes >= len(values))
        ).any():
            raise ValueError(f"Unexpected FinBench CF1 date codes for {name}")
        dates[name] = pd.to_datetime(np.asarray(values)[codes], format="%Y-%m-%d")
    return features, pd.DataFrame(dates)


def _finbench_labels(split: str) -> np.ndarray:
    rows, positives, _, digest = _FINBENCH_FILES[split]
    source_split = "val" if split == "validation" else split
    raw = _finbench_download(f"y_{source_split}.npy", digest)
    labels = np.load(BytesIO(raw), allow_pickle=False)
    if (
        labels.shape != (rows,)
        or not np.issubdtype(labels.dtype, np.integer)
        or not np.isin(labels, [0, 1]).all()
        or int(labels.sum()) != positives
    ):
        raise ValueError(f"Unexpected FinBench CF1 {split} label encoding or prevalence")
    return labels


def load_finbench_cf1(
    split: str = "anomaly_teaching", random_state: int = 42,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, dict]
    | tuple[np.ndarray, np.ndarray, dict]
):
    """Load FinBench CF1 for the course's anomaly or supervised exercises.

    With split="anomaly_teaching", return (X_fit, X_eval, y_eval, metadata).
    X_fit uses all published train rows in seeded order and loads no train
    labels. It is predominantly legitimate, with the source contamination.
    X_eval and y_eval use the published test split at its measured prevalence.

    With split="train", "validation", or "test", return (X, y, metadata)
    for that published split. Date frames in metadata align with returned
    arrays. Features exclude dates and labels and are returned without fitting
    a scaler or resampling. The released numeric values may reflect earlier
    preprocessing by the publisher.
    """
    if split == "anomaly_teaching":
        X_fit, fit_dates = _finbench_features("train")
        X_eval, eval_dates = _finbench_features("test")
        y_eval = _finbench_labels("test")
        order = np.random.default_rng(random_state).permutation(len(X_fit))
        metadata = {
            **DATASET_MANIFEST["finbench_cf1"],
            "split": split,
            "fit_source_split": "train",
            "eval_source_split": "test",
            "random_state": random_state,
            "fit_dates": fit_dates.iloc[order].reset_index(drop=True),
            "eval_dates": eval_dates,
            "prevalence": float(y_eval.mean()),
        }
        return X_fit[order], X_eval, y_eval, metadata

    if split not in _FINBENCH_FILES:
        raise ValueError("split must be 'anomaly_teaching', 'train', 'validation', or 'test'")
    features, dates = _finbench_features(split)
    labels = _finbench_labels(split)
    metadata = {
        **DATASET_MANIFEST["finbench_cf1"],
        "split": split,
        "dates": dates,
        "prevalence": float(labels.mean()),
    }
    return features, labels, metadata
