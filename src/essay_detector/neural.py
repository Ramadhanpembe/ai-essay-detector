import numpy as np
import tensorflow as tf
import keras
import keras_hub as hub

from .config import (BATCH_SIZE, BERT_VOCAB, CLASS_WEIGHT, FNET_EMBED_DIM, FNET_EPOCHS,
                     FNET_INTERMEDIATE_DIM, LSTM_EMBED_DIM, LSTM_EPOCHS, LSTM_MAX_TOKENS,
                     LSTM_UNITS, MLP_EPOCHS, MLP_FEATURES, MLP_NGRAMS, SEED, SEQUENCE_LEN)


def make_dataset(texts, labels=None, batch_size=BATCH_SIZE, shuffle=False, buffer_size=1024,
                 autotune=tf.data.AUTOTUNE):
    if labels is None:
        ds = tf.data.Dataset.from_tensor_slices(list(texts))
    else:
        ds = tf.data.Dataset.from_tensor_slices((list(texts), np.asarray(labels, dtype="float32")))
    if shuffle:
        ds = ds.shuffle(buffer_size=buffer_size, seed=SEED)
    return ds.batch(batch_size=batch_size).cache().prefetch(autotune)


def reduce_lr():
    return keras.callbacks.ReduceLROnPlateau(factor=0.2, patience=2, min_lr=1e-7)


def predict(model, ds):
    return model.predict(ds, verbose=0).ravel()


# ================================== FNet ==================================

def get_bert_vocab():
    from huggingface_hub import hf_hub_download
    repo_id, filename = BERT_VOCAB
    return hf_hub_download(repo_id=repo_id, filename=filename)


def train_fnet(train, valid, target, epochs=FNET_EPOCHS):
    """FNet encoder (Fourier transforms in place of attention) on WordPiece tokens"""
    tokenizer = hub.tokenizers.WordPieceTokenizer(
        vocabulary=get_bert_vocab(),
        sequence_length=SEQUENCE_LEN,
        strip_accents=True,
        lowercase=True)

    def format_dataset(text, label=None):
        if label is None:
            return tokenizer(text)
        return tokenizer(text), label

    model = keras.Sequential([
        keras.Input(shape=(SEQUENCE_LEN,), dtype="int32"),
        hub.layers.TokenAndPositionEmbedding(
            vocabulary_size=tokenizer.vocabulary_size(), sequence_length=SEQUENCE_LEN,
            embedding_dim=FNET_EMBED_DIM),
        hub.layers.FNetEncoder(intermediate_dim=FNET_INTERMEDIATE_DIM),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation="sigmoid")], name="fnet")

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["AUC"])
    model.fit(train.map(format_dataset), validation_data=valid.map(format_dataset),
              class_weight=CLASS_WEIGHT, epochs=epochs)
    return predict(model, target.map(format_dataset))


# ================================== MLP ==================================

def train_mlp(train, valid, target, epochs=MLP_EPOCHS):
    """Deep MLP on TF-IDF of word 3, 4 and 5-grams"""
    vectorizer = keras.layers.TextVectorization(max_tokens=MLP_FEATURES, pad_to_max_tokens=True,
                                                ngrams=MLP_NGRAMS, output_mode="tf_idf")
    vectorizer.adapt(train.map(lambda text, label: text))

    def preprocess_text(text, label=None):
        if label is None:
            return vectorizer(text)
        return vectorizer(text), label

    hidden = [32] * 6 + [64] * 2
    model = keras.Sequential(
        [keras.Input(shape=(MLP_FEATURES,))]
        + [keras.layers.Dense(units, activation="relu", kernel_initializer="he_normal") for units in hidden]
        + [keras.layers.Dropout(rate=0.3), keras.layers.Dense(1, activation="sigmoid")],
        name="mlp")

    model.compile(loss="binary_crossentropy", optimizer="rmsprop", metrics=["AUC"])
    model.fit(train.map(preprocess_text), validation_data=valid.map(preprocess_text),
              class_weight=CLASS_WEIGHT, epochs=epochs, callbacks=[reduce_lr()])
    return predict(model, target.map(preprocess_text))


# ================================== BiLSTM ==================================

def load_glove(path, vocabulary, embed_dim=LSTM_EMBED_DIM):
    """Builds the embedding matrix for the vocabulary, only keeping the GloVe words we need"""
    word_index = dict(zip(vocabulary, range(len(vocabulary))))
    embedding_matrix = np.zeros((len(vocabulary) + 2, embed_dim))

    found = 0
    with open(path, encoding="utf8") as f:
        for line in f:
            word, _, rest = line.rstrip().partition(" ")
            i = word_index.get(word)
            if i is not None:
                embedding_matrix[i] = np.asarray(rest.split(" "), dtype="float32")
                found += 1

    print(f"GloVe vectors found for {found} of {len(vocabulary)} words")
    return embedding_matrix


def train_bilstm(train, valid, target, glove_path=None, epochs=LSTM_EPOCHS):
    """Bidirectional LSTM, on frozen GloVe vectors if given, otherwise a trained embedding"""
    vectorizer = keras.layers.TextVectorization(LSTM_MAX_TOKENS, output_sequence_length=SEQUENCE_LEN)
    vectorizer.adapt(train.map(lambda text, label: text))
    vocabulary = vectorizer.get_vocabulary()

    if glove_path:
        embedding_matrix = load_glove(glove_path, vocabulary)
        embedding_layer = keras.layers.Embedding(len(vocabulary) + 2, LSTM_EMBED_DIM, trainable=False)
        embedding_layer.build((1,))
        embedding_layer.set_weights([embedding_matrix])
    else:
        embedding_layer = keras.layers.Embedding(len(vocabulary) + 2, LSTM_EMBED_DIM)

    inputs = keras.Input(shape=(SEQUENCE_LEN,), dtype="int64")
    embeddings = embedding_layer(inputs)

    Z = keras.layers.Bidirectional(keras.layers.LSTM(LSTM_UNITS))(embeddings)
    Z = keras.layers.Dropout(0.1)(Z)
    outputs = keras.layers.Dense(1, activation="sigmoid")(Z)

    model = keras.Model(inputs=inputs, outputs=outputs, name="bilstm")
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["AUC"])
    model.fit(train.map(lambda text, label: (vectorizer(text), label)),
              validation_data=valid.map(lambda text, label: (vectorizer(text), label)),
              epochs=epochs, callbacks=[reduce_lr()])
    return predict(model, target.map(lambda text: vectorizer(text)))
