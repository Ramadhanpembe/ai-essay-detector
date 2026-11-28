"""BPE tokenizer + TF-IDF n-grams + a soft-voting ensemble of linear models and LightGBM.

This is the approach many top public notebooks in the competition used, and it gave
my best leaderboard score. The trick is that the tokenizer and the TF-IDF vocabulary
are fit on the essays being scored, not on the training set, so the n-grams the
models look at are the ones that actually appear in the target essays.
"""
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
from tqdm.auto import tqdm

from .config import BPE_LOWERCASE, BPE_VOCAB_SIZE, SEED, TFIDF_NGRAMS, TFIDF_WEIGHTS


def train_iterator_bpe(texts):
    for i in range(0, len(texts), 1000):
        yield texts[i: i + 1000]


def train_bpe_tokenizer(texts, vocab_size=BPE_VOCAB_SIZE, lowercase=BPE_LOWERCASE):
    raw_tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    raw_tokenizer.normalizer = normalizers.Sequence(
        [normalizers.NFC()] + ([normalizers.Lowercase()] if lowercase else []))

    raw_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()

    special_tokens = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]

    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special_tokens)
    raw_tokenizer.train_from_iterator(train_iterator_bpe(list(texts)), trainer=trainer)
    return raw_tokenizer


def tokenize(tokenizer, texts, desc="tokenizing"):
    return [encoding.tokens for encoding in tqdm(tokenizer.encode_batch(list(texts)), desc=desc)]


def identity(tokens):
    return tokens


def vectorize(train_tokens, target_tokens):
    # first pass only to collect the n-gram vocabulary of the target essays
    vectorizer = TfidfVectorizer(ngram_range=TFIDF_NGRAMS, lowercase=False, analyzer="word",
    sublinear_tf=True, token_pattern=None, tokenizer=identity, preprocessor=identity)

    vectorizer.fit(target_tokens)
    vocabulary = vectorizer.vocabulary_

    vectorizer = TfidfVectorizer(ngram_range=TFIDF_NGRAMS, lowercase=False, analyzer="word",
    sublinear_tf=True, token_pattern=None, vocabulary=vocabulary, tokenizer=identity,
    preprocessor=identity)

    train_ds = vectorizer.fit_transform(train_tokens)
    target_ds = vectorizer.transform(target_tokens)
    del vectorizer
    return train_ds, target_ds


def build_ensemble():
    mnb = MultinomialNB(alpha=0.02)

    sgd1 = SGDClassifier(max_iter=8000, tol=1e-4, loss="modified_huber", random_state=SEED)
    sgd2 = SGDClassifier(max_iter=2000, tol=0.001, loss="modified_huber", alpha=1e-5, random_state=SEED)

    lgb = LGBMClassifier(colsample_bytree=0.6559759778010412,
                         learning_rate=0.00022594750059631632, max_depth=3,
                         n_estimators=1930, random_state=0, reg_lambda=18.85063969541854,
                         subsample=0.7760470771537278, verbose=-1)

    return VotingClassifier(
        estimators=[("mnb", mnb), ("sgd1", sgd1), ("sgd2", sgd2), ("lgb", lgb)],
        weights=[TFIDF_WEIGHTS[name] for name in ("mnb", "sgd1", "sgd2", "lgb")],
        voting="soft",
        n_jobs=-1
    )


def fit_predict(train_texts, train_labels, target_texts):
    """Fits tokenizer, vectorizer and ensemble for these target essays, returns P(AI) for each"""
    tokenizer = train_bpe_tokenizer(target_texts)

    target_tokens = tokenize(tokenizer, target_texts, desc="tokenizing target")
    train_tokens = tokenize(tokenizer, train_texts, desc="tokenizing train")

    train_ds, target_ds = vectorize(train_tokens, target_tokens)
    print(f"TF-IDF matrix: {train_ds.shape[0]} essays x {train_ds.shape[1]} n-grams")

    ensemble = build_ensemble()
    ensemble.fit(train_ds, train_labels)
    return ensemble.predict_proba(target_ds)[:, 1]
