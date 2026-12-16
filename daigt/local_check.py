"""Local check of the TF-IDF half of the 2nd place kernel (the deberta half needs
the 10GB weights + GPU, so it only runs on kaggle).

Runs the kernel's own get_prediction1() unchanged; only the /kaggle/input paths
are pointed at a temp folder holding a held-out split of DAIGT v2.

    python local_check.py --n-train 8000 --n-test 1500 [--typos 0.02]
"""
import argparse
import ast
import contextlib
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
KERNEL = HERE / "kernel" / "daigt-2nd-place-rerun.py"
DAIGT = HERE / "data" / "daigt-v2-train-dataset.zip"  # read straight from the zip (low disk)


def load_function(name, input_dir):
    src = KERNEL.read_text(encoding="utf-8-sig")
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    code = ast.get_source_segment(src, node).replace("/kaggle/input", str(input_dir).replace("\\", "/"))
    ns = {}
    exec(compile(code, str(KERNEL), "exec"), ns)
    return ns[name]


def add_typos(text, rate, rng):
    # rough imitation of the character noise in the hidden test
    chars = list(text)
    for i in range(len(chars)):
        if chars[i].isalpha() and rng.random() < rate:
            op = rng.random()
            if op < 0.4:
                chars[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
            elif op < 0.7:
                chars[i] = ""
            else:
                chars[i] = chars[i] + chars[i]
    return "".join(chars)


def make_split(n_train, n_test, seed, typos=0.0):
    df = pd.read_csv(DAIGT).drop_duplicates(subset=["text"]).reset_index(drop=True)
    seven = df[df["RDizzl3_seven"]]  # the 7 prompts used by the hidden test
    test = seven.groupby("label").sample(n=n_test // 2, random_state=seed)  # balanced
    rest = df.drop(test.index)
    train = rest.sample(min(n_train, len(rest)), random_state=seed)
    if typos:
        rng = random.Random(seed)
        test = test.assign(text=[add_typos(t, typos, rng) for t in test["text"]])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def run(train, test, workdir):
    comp = workdir / "llm-detect-ai-generated-text"
    ext = workdir / "daigt-v2-train-dataset"
    comp.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    ids = [f"t{i:05d}" for i in range(len(test))]
    pd.DataFrame({"id": ids, "prompt_id": 0, "text": test["text"]}).to_csv(comp / "test_essays.csv", index=False)
    pd.DataFrame({"id": ids, "generated": 0.5}).to_csv(comp / "sample_submission.csv", index=False)
    shutil.copy(HERE / "data" / "comp" / "train_essays.csv", comp / "train_essays.csv")
    train.to_csv(ext / "train_v2_drcat_02.csv", index=False)
    get_prediction1 = load_function("get_prediction1", workdir)
    # newer joblib hands workers read-only memmaps, which the 2024 code trips on;
    # max_nbytes=None keeps arrays in memory. kaggle runs the pinned 2024 image.
    # stdout is dropped because the kernel prints its whole tf-idf vocab.
    from joblib import parallel_config
    with parallel_config(max_nbytes=None), open(os.devnull, "w", encoding="utf-8") as null, contextlib.redirect_stdout(null):
        preds = get_prediction1()
    return np.asarray(preds, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-test", type=int, default=1500)
    ap.add_argument("--typos", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train, test = make_split(args.n_train, args.n_test, args.seed, args.typos)
    print(f"train {len(train)} essays ({train['label'].mean():.0%} generated) | "
          f"held-out test {len(test)} essays from the 7 test prompts, typos={args.typos}")
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        preds = run(train, test, Path(tmp))
    assert len(preds) == len(test) and np.isfinite(preds).all()
    print(f"TF-IDF ensemble AUC = {roc_auc_score(test['label'], preds):.4f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
