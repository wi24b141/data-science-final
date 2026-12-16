import pandas as pd
import pytest

from salon import config, segments


def test_persona_names_unique_k8():
    path = config.ARTIFACTS_DIR / "client_segments.csv"
    if not path.exists():
        pytest.skip("needs artifacts/client_segments.csv from notebook 02")
    features = pd.read_csv(path)[segments.FEATURE_COLS]
    assert segments.N_PERSONAS == 8
    labels = segments.build_pipeline(segments.N_PERSONAS).fit(features)["kmeans"].labels_
    names = features.groupby(labels).mean().apply(segments.name_cluster, axis=1)
    assert names.nunique() == 8
    assert {"Eye & Specialty Treatment Clients", "Skincare Retail Buyers"} <= set(names)
