import time

import keras
import numpy as np
from sklearn.metrics import roc_auc_score

from . import tfidf_ensemble
from .config import ALL_MODELS, ENSEMBLE_WEIGHTS, SEED
from .data import find_chars_to_remove, make_preprocessor, train_valid_split


def ensemble(*args, weights=None):
    if weights is not None and len(weights) != len(args):
        raise ValueError("Number of weights should match the number of arrays.")
    if weights is None:
        weights = [1.0] * len(args)
    weighted_sum = sum(w * np.asarray(arr) for w, arr in zip(weights, args))
    predictions = weighted_sum / sum(weights)
    return predictions


def run_models(train_df, target_texts, models=ALL_MODELS, epochs=None, glove_path=None, raw_tfidf=False):
    """Trains every chosen model on train_df and returns {model: P(AI) for each target text}.

    epochs overrides the per-model default (handy for quick runs).
    raw_tfidf runs the TF-IDF ensemble on the original text, like the best leaderboard submission,
    instead of the cleaned text the neural ensemble uses.
    """
    keras.utils.set_random_seed(SEED)

    chars_to_remove = find_chars_to_remove(train_df)
    preprocessing = make_preprocessor(chars_to_remove)
    print(f"Removing {len(chars_to_remove)} characters that only appear in AI essays")

    train_text = train_df["text"].map(preprocessing)
    target_text = [preprocessing(t) for t in target_texts]
    labels = train_df["label"].values

    preds, timings = {}, {}

    if "tfidf" in models:
        t0 = time.perf_counter()
        if raw_tfidf:
            preds["tfidf"] = tfidf_ensemble.fit_predict(train_df["text"].tolist(), labels, list(target_texts))
        else:
            preds["tfidf"] = tfidf_ensemble.fit_predict(train_text.tolist(), labels, target_text)
        timings["tfidf"] = time.perf_counter() - t0

    neural = [m for m in models if m != "tfidf"]
    if neural:
        from . import neural as nn

        # the neural models hold out 20% of the training essays for validation, like the notebook
        nn_train, nn_valid = train_valid_split(train_df.assign(text=train_text))
        train_ds = nn.make_dataset(nn_train["text"], nn_train["label"], shuffle=True)
        valid_ds = nn.make_dataset(nn_valid["text"], nn_valid["label"])
        target_ds = nn.make_dataset(target_text)

        trainers = {
            "fnet": lambda **kw: nn.train_fnet(train_ds, valid_ds, target_ds, **kw),
            "mlp": lambda **kw: nn.train_mlp(train_ds, valid_ds, target_ds, **kw),
            "bilstm": lambda **kw: nn.train_bilstm(train_ds, valid_ds, target_ds, glove_path=glove_path, **kw),
        }
        for name in neural:
            print(f"\n{'=' * 40} {name} {'=' * 40}")
            t0 = time.perf_counter()
            kwargs = {"epochs": epochs} if epochs else {}
            preds[name] = trainers[name](**kwargs)
            timings[name] = time.perf_counter() - t0

    return preds, timings


def combine(preds):
    names = [name for name in ALL_MODELS if name in preds]
    return ensemble(*(preds[n] for n in names), weights=[ENSEMBLE_WEIGHTS[n] for n in names])


def evaluate(df, models=ALL_MODELS, epochs=None, glove_path=None, raw_tfidf=False):
    """Holds out 20% of the essays, trains on the rest and reports ROC AUC for every model"""
    train_df, test_df = train_valid_split(df, random_state=SEED + 1)
    print(f"Training on {len(train_df)} essays, testing on {len(test_df)}")

    preds, timings = run_models(train_df, test_df["text"].tolist(), models=models, epochs=epochs,
                                glove_path=glove_path, raw_tfidf=raw_tfidf)

    y_true = test_df["label"].values
    results = {name: {"roc_auc": round(roc_auc_score(y_true, p), 4), "seconds": round(timings[name])}
               for name, p in preds.items()}
    if len(preds) > 1:
        results["ensemble"] = {"roc_auc": round(roc_auc_score(y_true, combine(preds)), 4),
                               "seconds": round(sum(timings.values()))}
    return results


def predict(train_df, essays_df, models=ALL_MODELS, epochs=None, glove_path=None, raw_tfidf=False):
    preds, _ = run_models(train_df, essays_df["text"].tolist(), models=models, epochs=epochs,
                          glove_path=glove_path, raw_tfidf=raw_tfidf)
    submission = essays_df[["id"]].copy()
    submission["generated"] = combine(preds)
    return submission
