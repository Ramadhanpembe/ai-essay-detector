import re

import pandas as pd

from .config import HUMAN_SAMPLE, HUMAN_SOURCE, SEED, VALID_SIZE


def load_train(path, sample=None):
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    if sample and sample < len(df):
        from sklearn.model_selection import train_test_split

        # keep the human/AI ratio when taking a smaller sample for quick runs
        df, _ = train_test_split(df, train_size=sample, stratify=df["label"], random_state=SEED)
        df = df.reset_index(drop=True)

    print(f"Loaded {len(df)} essays ({(df['label'] == 0).sum()} human, {(df['label'] == 1).sum()} AI)")
    return df


def load_essays(path):
    """Essays to score: needs an `id` and a `text` column, like the competition's test_essays.csv"""
    df = pd.read_csv(path)
    missing = {"id", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(sorted(missing))}")
    return df


def find_chars_to_remove(df, human_sample=HUMAN_SAMPLE):
    """Characters used by the non-human essays that no human essay in the sample uses"""
    if "source" in df.columns and (df["source"] == HUMAN_SOURCE).any():
        human = df[df["source"] == HUMAN_SOURCE]
        other = df[df["source"] != HUMAN_SOURCE]
    else:
        human = df[df["label"] == 0]
        other = df[df["label"] == 1]

    human = human.sample(n=min(human_sample, len(human)), random_state=SEED)

    all_human = set("".join(human["text"].tolist()))
    others = set("".join(other["text"].tolist()))
    return "".join(sorted(c for c in others if c not in all_human))


def make_preprocessor(chars_to_remove):
    translation_table = str.maketrans("", "", chars_to_remove)

    def preprocessing(text):
        text = str(text).replace("\n", " ")
        text = text.translate(translation_table)
        text = re.sub(r"[^\x00-\x7F]+", "", text)
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
        text = re.sub(r"[!\"#$%&()*+,-./:;<=>?@[\]^_`{|}~]", " ", text)
        text = re.sub(r"[0123456789]", "", text)
        text = re.sub(r"(\s+)", " ", text)
        text = re.sub(r"^(\s+)", "", text)
        text = text.replace("'", "")
        return text.lower()

    return preprocessing


def train_valid_split(df, valid_size=VALID_SIZE, random_state=SEED):
    train_df = df.sample(frac=1 - valid_size, random_state=random_state)
    valid_df = df.drop(train_df.index)
    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True)
