"""Pipeline Prefect : code quality + data/modèle."""

import argparse
import subprocess
import sys

from prefect import flow, task

import main as ml

FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec
    print(result.stdout, result.stderr)
    return result.returncode


# ---------- TASKS : code ----------
@task(name="Récupérer le projet (git pull)")
def git_pull():
    rc = run_cmd(["git", "pull", "origin", "main"])
    if rc != 0:
        raise RuntimeError("Échec du git pull")


@task(name="Installer les dépendances")
def install_dependencies():
    cmd = [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
    if run_cmd(cmd) != 0:
        raise RuntimeError("Échec de l'installation")


@task(name="Formatage (black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="Qualité (flake8)")
def quality_code():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=88", *FILES])


@task(name="Sécurité (bandit)")
def security_code():
    run_cmd([sys.executable, "-m", "bandit", "-ll", "-q", *FILES])


@task(name="Tests unitaires (pytest)")
def unit_tests():
    rc = run_cmd([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])
    if rc != 0:
        raise RuntimeError("Tests unitaires en échec")


# ---------- TASKS : data / modèle ----------
@task(name="Préparation des données")
def prepare_task():
    return ml.prepare()


@task(name="Entraînement du modèle")
def train_task(X_train, y_train):
    return ml.train(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save_task(model):
    ml.save(model)


@task(name="Charger le modèle")
def load_task():
    return ml.load()


@task(name="Évaluer le modèle")
def evaluate_task(model, X_test, y_test):
    return ml.evaluate(model, X_test, y_test)


# ---------- FLOWS ----------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    git_pull()
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    model = load_task()
    X_train, X_test, y_train, y_test = prepare_task()
    evaluate_task(model, X_test, y_test)


@flow(name="all")
def all_flow():
    code_flow()
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    evaluate_task(model, X_test, y_test)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "all": all_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
