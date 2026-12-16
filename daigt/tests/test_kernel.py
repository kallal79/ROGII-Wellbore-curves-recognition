import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import local_check as L  # noqa: E402

ORIGINAL = Path(r"C:\Users\USER\AppData\Local\Temp\claude\19885fc6a2a62d7d\e330b132-f91c-4683-983d-4c4e00ed7310"
                r"\scratchpad\daigt_nb\wowfattie__daigt-2nd-place\daigt-2nd-place.py")


GUARD = """    if tf_train.nnz == 0:
        # commit run: the 3 placeholder test essays share no n-grams with train, so every
        # feature is empty and catboost refuses to fit. the real test never gets here.
        return np.zeros(len(test))

"""


def test_kernel_is_the_original_plus_credit_line_and_guard():
    ours = L.KERNEL.read_text(encoding="utf-8-sig")
    first, rest = ours.split("\n", 1)
    assert first.startswith("# rerun of Guanshuo Xu's 2nd place solution")
    if ORIGINAL.exists():
        original = ORIGINAL.read_text(encoding="utf-8")
        anchor = "    if len(test.text.values) <= 0:"
        assert original.count(anchor) == 1
        assert rest == original.replace(anchor, GUARD + anchor)  # nothing else changed


def test_commit_run_with_real_placeholder_test(tmp_path):
    # the visible test_essays.csv is 3 dummy lines ("Aaa bbb ccc."); this crashed v1 on kaggle
    if not L.DAIGT.exists():
        pytest.skip("DAIGT v2 not downloaded")
    train, _ = L.make_split(n_train=400, n_test=60, seed=1)
    test = pd.read_csv(L.HERE / "data" / "comp" / "test_essays.csv")
    preds = L.run(train, test, tmp_path)
    assert preds.shape == (3,) and np.isfinite(preds).all()


def test_kernel_paths_and_outputs():
    src = L.KERNEL.read_text(encoding="utf-8-sig")
    assert "sub_df.to_csv('submission.csv', index=False)" in src
    assert "llm-detect-ai-generated-text/test_essays.csv" in src
    assert "pred_prob = 0.625*pred_prob0.argsort().argsort() + 0.375*pred_prob1.argsort().argsort()" in src


@pytest.fixture(scope="module")
def small_split():
    if not L.DAIGT.exists():
        pytest.skip("DAIGT v2 not downloaded")
    return L.make_split(n_train=400, n_test=60, seed=1)


def test_commit_run_with_three_essays(small_split, tmp_path):
    # the visible test_essays.csv has 3 rows; the tf-idf branch must still work
    train, test = small_split
    preds = L.run(train, test.head(3), tmp_path)
    assert preds.shape == (3,) and np.isfinite(preds).all()


def test_small_holdout_beats_chance(small_split, tmp_path):
    train, test = small_split
    preds = L.run(train, test, tmp_path)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(test["label"], preds) > 0.75


def test_rank_blend_is_valid_submission():
    rng = np.random.default_rng(0)
    p0, p1 = rng.random(50), rng.random(50)
    blend = 0.625 * p0.argsort().argsort() + 0.375 * p1.argsort().argsort()
    sub = pd.DataFrame({"id": [f"x{i}" for i in range(50)], "generated": blend})
    assert list(sub.columns) == ["id", "generated"]
    assert sub["id"].is_unique and np.isfinite(sub["generated"]).all()
    # a rank blend keeps the order when both models agree
    same = 0.625 * p0.argsort().argsort() + 0.375 * p0.argsort().argsort()
    assert (np.argsort(same) == np.argsort(p0)).all()
