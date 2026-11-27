"""Point d'entrée : exécute les étapes du pipeline via CLI."""

import argparse

import model_pipeline as mp


def prepare():
    return mp.prepare_data()


def train(X_train, y_train):
    return mp.train_model(X_train, y_train)


def save(model):
    mp.save_model(model)


def load():
    return mp.load_model()


def evaluate(model, X_test, y_test):
    return mp.evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["train", "evaluate", "all"], default="all")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = prepare()
    if args.step in ("train", "all"):
        model = train(X_train, y_train)
        save(model)
    if args.step in ("evaluate", "all"):
        evaluate(load(), X_test, y_test)
