import os
from pathlib import Path


DATA_DIR = Path(os.getenv("ESSAY_DATA_DIR", "data"))
OUTPUT_DIR = Path(os.getenv("ESSAY_OUTPUT_DIR", "outputs"))

# DAIGT v2: ~45k human (Persuade corpus) and LLM essays, the training set used for the final submissions
TRAIN_DATASET = "thedrcat/daigt-v2-train-dataset"
TRAIN_FILE = DATA_DIR / "daigt-v2" / "train_v2_drcat_02.csv"

COMPETITION = "llm-detect-ai-generated-text"
COMPETITION_DIR = DATA_DIR / "competition"

SEED = 42
VALID_SIZE = 0.2

# Characters that show up in LLM essays but never in human ones are stripped,
# so the models can't learn the dataset's quirks instead of the writing
HUMAN_SOURCE = "persuade_corpus"
HUMAN_SAMPLE = 6000

# ============================== TF-IDF ensemble ==============================
BPE_VOCAB_SIZE = 30522
BPE_LOWERCASE = False
TFIDF_NGRAMS = (3, 5)
TFIDF_WEIGHTS = {"mnb": 0.1, "sgd1": 0.2, "sgd2": 0.2, "lgb": 0.5}

# ============================== Neural models ==============================
SEQUENCE_LEN = 512
BATCH_SIZE = 64
CLASS_WEIGHT = {0: 2, 1: 1}  # human essays are the class that matters, so they weigh double

# FNet transformer on WordPiece tokens
FNET_EMBED_DIM = 128
FNET_INTERMEDIATE_DIM = 128
FNET_EPOCHS = 5
BERT_VOCAB = ("google-bert/bert-base-uncased", "vocab.txt")

# MLP on Keras TF-IDF n-grams
MLP_FEATURES = 20_000
MLP_NGRAMS = (3, 4, 5)
MLP_EPOCHS = 20

# BiLSTM, with frozen GloVe vectors when a GloVe file is given
LSTM_EMBED_DIM = 300
LSTM_MAX_TOKENS = 20_000
LSTM_UNITS = 128
LSTM_EPOCHS = 20

# Final weighted average, the weights from the last submitted version of the notebook
ENSEMBLE_WEIGHTS = {"fnet": 1.1, "mlp": 1.2, "tfidf": 1.2, "bilstm": 1.0}

ALL_MODELS = list(ENSEMBLE_WEIGHTS)
