from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.features.store import build_online_feature_frame, load_feature_store
from ml.training.data import ModelPreprocessor, transform_online_features


class OnlineFeatureProvider:
    """Serve request context with precomputed Feast customer/merchant features."""

    def __init__(
        self,
        feature_store: object,
        preprocessor: ModelPreprocessor | None = None,
    ) -> None:
        self.feature_store = feature_store
        self.preprocessor = preprocessor

    @classmethod
    def from_paths(
        cls,
        repo_path: str | Path,
        preprocessor_path: str | Path | None = None,
    ) -> "OnlineFeatureProvider":
        preprocessor = None
        if preprocessor_path is not None:
            path = Path(preprocessor_path)
            if not path.is_file():
                raise FileNotFoundError(f"Preprocessor file does not exist: {path}")
            with path.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
            if not isinstance(state, dict):
                raise ValueError(f"Preprocessor file must contain a JSON object: {path}")
            preprocessor = ModelPreprocessor.from_dict(state)
        return cls(load_feature_store(repo_path), preprocessor)

    def get_features(self, transaction: Mapping[str, Any]) -> pd.DataFrame:
        return build_online_feature_frame(self.feature_store, transaction)

    def get_model_input(self, transaction: Mapping[str, Any]) -> np.ndarray:
        if self.preprocessor is None:
            raise RuntimeError(
                "A fitted preprocessor is required to build model input; "
                "provide preprocessor_path or pass it to the constructor"
            )
        return transform_online_features(self.preprocessor, self.get_features(transaction))
