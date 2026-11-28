"""Fast tests on a tiny synthetic set, no Kaggle data or neural training needed."""
import numpy as np
import pandas as pd
import pytest

from essay_detector import tfidf_ensemble
from essay_detector.cli import main
from essay_detector.data import find_chars_to_remove, load_train, make_preprocessor, train_valid_split
from essay_detector.pipeline import combine, ensemble

HUMAN = [
    "i think schools shoud let students pick there own classes because its more fun",
    "cars are bad for the enviroment and people should ride bikes more often i guess",
    "my opinion is that summer projects are a waste of time for most students honestly",
    "phones in class are distracting but sometimes they help with reseach",
]
AI = [
    "In conclusion, it is evident that allowing students to choose their courses fosters engagement.",
    "Furthermore, reducing car usage offers numerous environmental benefits for communities worldwide.",
    "Ultimately, summer projects provide valuable opportunities for students to develop essential skills.",
    "Moreover, the use of mobile devices in classrooms presents both challenges and opportunities—notably.",
]


@pytest.fixture
def essays():
    rows = [{"text": f"{t} ({i})", "label": 0, "source": "persuade_corpus"} for i in range(5) for t in HUMAN]
    rows += [{"text": f"{t} ({i})", "label": 1, "source": "llama2_chat"} for i in range(5) for t in AI]
    return pd.DataFrame(rows)


def test_chars_to_remove_only_takes_ai_characters(essays):
    chars = find_chars_to_remove(essays)
    assert "—" in chars  # the em dash only appears in the AI essays
    assert "e" not in chars


def test_preprocessing():
    clean = make_preprocessor("—")
    assert clean("Hello World—It's 2024!\nNewé line") == "hello world its new line"
    assert clean("camelCase") == "camel case"


def test_train_valid_split_has_no_overlap(essays):
    train, valid = train_valid_split(essays, valid_size=0.25)
    assert len(train) + len(valid) == len(essays)
    assert not set(train["text"]) & set(valid["text"])


def test_load_train_sample_keeps_ratio(tmp_path, essays):
    path = tmp_path / "train.csv"
    essays.to_csv(path, index=False)
    df = load_train(path, sample=20)
    assert len(df) == 20
    assert df["label"].sum() == 10


def test_ensemble_weights():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert np.allclose(ensemble(a, b, weights=[3, 1]), [0.75, 0.25])
    with pytest.raises(ValueError):
        ensemble(a, b, weights=[1])


def test_combine_uses_only_models_that_ran():
    preds = {"tfidf": np.array([1.0]), "bilstm": np.array([0.0])}
    # tfidf weight 1.2, bilstm weight 1.0
    assert np.allclose(combine(preds), [1.2 / 2.2])


def test_tfidf_ensemble_separates_the_classes(essays, monkeypatch):
    # a tiny vocabulary so the BPE trainer works on 40 short essays
    monkeypatch.setattr(tfidf_ensemble, "BPE_VOCAB_SIZE", 300)
    train, target = train_valid_split(essays, valid_size=0.25)
    probs = tfidf_ensemble.fit_predict(train["text"].tolist(), train["label"].values, target["text"].tolist())

    assert probs.shape == (len(target),)
    human = probs[target["label"].values == 0]
    ai = probs[target["label"].values == 1]
    assert ai.mean() > human.mean()


def test_cli_rejects_missing_train_file(tmp_path):
    with pytest.raises(SystemExit):
        main(["evaluate", "--train", str(tmp_path / "missing.csv"), "--models", "tfidf"])
