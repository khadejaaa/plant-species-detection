"""Entraînement CPU. Lancer depuis le dossier du projet."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers as L

IMG_SIZE = 160
BATCH_SIZE = 32
FAST_LAB_MODE = False
BASE_EPOCHS, HEAD_EPOCHS, FINETUNE_EPOCHS = 5, 4, 3
SHAPE = (IMG_SIZE, IMG_SIZE, 3)


def datasets(fast):
    splits = (["train[:40%]", "train[40%:55%]", "train[55%:70%]"] if fast else
              ["train[:65%]", "train[65%:82%]", "train[82%:]"])
    parts, info = tfds.load("tf_flowers", split=splits, with_info=True,
                            as_supervised=True, try_gcs=False)
    labels = info.features["label"].names
    augmentation = tf.keras.Sequential([
        L.RandomFlip("horizontal"), L.RandomRotation(0.15), L.RandomZoom(0.15)
    ], name="augmentation")

    def resize(x, y):
        return tf.image.resize(x, SHAPE[:2]), y

    # Le cache précède l’augmentation pour renouveler les tirages à chaque époque.
    train, val, test = [d.map(resize, num_parallel_calls=2).cache() for d in parts]
    counts = np.bincount([int(y) for _, y in train], minlength=len(labels))
    audit = dict(zip(labels, counts.tolist()))
    print("Apprentissage", audit, "Tailles", [len(d) for d in parts])
    train = train.shuffle(500).batch(BATCH_SIZE).map(
        lambda x, y: (augmentation(x, training=True), y)).prefetch(1)
    return train, val.batch(BATCH_SIZE).prefetch(1), test.batch(BATCH_SIZE), labels, audit


def build_baseline_cnn(input_shape, n_classes):
    inputs = tf.keras.Input(shape=input_shape)
    x = L.Rescaling(1 / 255)(inputs)
    for filters in (32, 64, 128):
        x = L.Conv2D(filters, 3, strides=2 if filters == 32 else 1,
                     activation="relu")(x)
        x = L.BatchNormalization()(x)
        x = L.MaxPooling2D()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    return tf.keras.Model(inputs, L.Dense(n_classes, activation="softmax")(x),
                          name="baseline_cnn")


def build_mobilenet_model(input_shape, n_classes):
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape,
                                             include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=input_shape)
    x = L.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.25)(x)
    model = tf.keras.Model(inputs, L.Dense(n_classes, activation="softmax")(x),
                           name="mobilenet_v2")
    return model, base


def evaluate_on_test(model, dataset, labels):
    truth, predictions = [], []
    for x, y in dataset:
        truth.extend(y.numpy())
        predictions.extend(np.argmax(model(x, training=False), axis=1))
    ids = list(range(len(labels)))
    matrix = confusion_matrix(truth, predictions, labels=ids)
    options = dict(labels=ids, target_names=labels, zero_division=0)
    print(model.name, matrix, classification_report(truth, predictions, digits=3,
                                                    **options), sep="\n")
    return dict(matrix=matrix.tolist(), report=classification_report(
        truth, predictions, output_dict=True, **options))


def main(fast):
    tf.keras.utils.set_random_seed(42)
    train, val, test, labels, counts = datasets(fast)
    dest = Path("essai" if fast else ".")
    dest.mkdir(exist_ok=True)
    results = dict(counts=counts, labels=labels, fast=fast)

    def fit(model, epochs, rate):
        model.compile(optimizer=tf.keras.optimizers.Adam(rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model.fit(train, validation_data=val, epochs=epochs, verbose=2).history

    start = time.perf_counter()
    cnn = build_baseline_cnn(SHAPE, len(labels))
    history = fit(cnn, BASE_EPOCHS, 1e-3)
    results[cnn.name] = dict(seconds=time.perf_counter()-start, history=history,
                             validation=history["val_accuracy"][-1])
    start = time.perf_counter()
    mobile, base = build_mobilenet_model(SHAPE, len(labels))
    head = fit(mobile, HEAD_EPOCHS, 1e-3)
    base.trainable = True
    for layer in base.layers[:-25]:
        layer.trainable = False
    tuned = fit(mobile, FINETUNE_EPOCHS, 1e-4)
    results[mobile.name] = dict(seconds=time.perf_counter()-start, head=head,
                                history=tuned, validation=tuned["val_accuracy"][-1])
    best = max([mobile, cnn], key=lambda m: results[m.name]["validation"])
    results["selected"] = best.name
    best.save(dest / "best_plant_species_model.keras")
    (dest / "species_labels.json").write_text(json.dumps(labels, indent=2))
    for model in (cnn, mobile):
        results[model.name].update(evaluate_on_test(model, test, labels))
    (dest / "metrics.json").write_text(json.dumps(results, indent=2))
    print("Modèle retenu", best.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", default=FAST_LAB_MODE)
    main(parser.parse_args().fast)
