"""Fast checks; the full pipeline smoke test uses a tiny random RoBERTa (no downloads)."""
import numpy as np

from medsent.data import make_sample_data, rating_to_label
from medsent.ensemble import ConfidenceWeightedEnsemble, meta_features
from medsent.features import handcrafted_features
from medsent.preprocess import clean_text, preprocess_frame, segment


def test_preprocess_standardises():
    t = clean_text("Zoloft is sooooo good @doc #anxiety https://x.co 😊")
    assert "sertraline" in t and "<user>" in t and "<url>" in t and "anxiety" in t
    assert "sooo" not in t and "smiling" in t


def test_segment_long_text():
    text = " ".join(["This is a sentence."] * 120)
    assert all(len(s.split()) <= 200 for s in segment(text, 200))


def test_rating_mapping():
    assert [rating_to_label(r) for r in (1, 4, 5, 6, 7, 10)] == \
        ["negative", "negative", "neutral", "neutral", "positive", "positive"]


def test_features_and_dedup():
    df = preprocess_frame(make_sample_data(80))
    f = handcrafted_features(df)
    assert {"vader_compound", "tb_polarity", "n_med_mentions", "cat_antidepressant"} <= set(f.columns)
    assert not f.isna().any().any()


def test_ensemble_shapes():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 90)
    p1 = np.eye(3)[y] * 0.6 + 0.4 * rng.dirichlet([1, 1, 1], 90)
    p2 = rng.dirichlet([1, 1, 1], 90)
    assert meta_features(p1, p2).shape == (90, 13)
    ens = ConfidenceWeightedEnsemble(n_trials=10).fit(p1, p2, y)
    p = ens.predict_proba(p1, p2)
    assert p.shape == (90, 3) and np.allclose(p.sum(1), 1)


def test_end_to_end_smoke(tmp_path):
    import yaml
    from medsent.train import run
    cfg = yaml.safe_load(open("configs/default.yaml"))
    cfg["roberta"].update(model_name="tiny-random", epochs=1)
    cfg["ensemble"]["optuna_trials"] = 5
    cfg["cv"]["n_folds"] = 2
    comp = run(cfg, make_sample_data(200), tmp_path, "sample", skip_baselines=True, max_folds=1)
    assert "roberta_xgboost_ensemble" in comp.index
    assert (tmp_path / "RESULTS.md").exists()


def test_stacking_mode():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 60)
    p1, p2 = rng.dirichlet([1, 1, 1], 60), rng.dirichlet([1, 1, 1], 60)
    ens = ConfidenceWeightedEnsemble(mode="stacking").fit(p1, p2, y)
    assert np.allclose(ens.predict_proba(p1, p2), ens.meta.predict_proba(meta_features(p1, p2)))
