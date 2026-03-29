"""
train.py
-----------------------------------------------------------------------------
End-to-end training pipeline for the Intelligent Firewall System.

Usage
-----
    # Use synthetic data (generated automatically)
    python train.py

    # Use real dataset (NSL-KDD / CICIDS2017 / UNSW-NB15)
    python train.py --dataset data/raw/KDDTrain+.txt

    # Train a specific model
    python train.py --model rf
    python train.py --model svm
    python train.py --model lr
    python train.py --model ensemble

    # Tune sample size for SVM (faster)
    python train.py --model svm --max_samples 20000
"""

import sys
import os
import argparse
import time

# -- Path setup ------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))

from data.generate_synthetic import generate
from src.preprocessing        import load_dataset, Preprocessor, split_dataset
from src.models               import (
    LogisticRegressionModel, SVMModel, RandomForestModel,
    ModelEnsemble, build_model,
)
from src.evaluator import (
    compute_metrics, print_metrics,
    plot_confusion_matrix, plot_roc_curves,
    plot_feature_importance, plot_model_comparison,
    save_report,
)

# -- Defaults --------------------------------------------------------------
DATASET_PATH = "data/processed/network_traffic.csv"
MODEL_DIR    = "outputs/models"
PLOT_DIR     = "outputs/plots"
REPORT_DIR   = "outputs/reports"


def parse_args():
    p = argparse.ArgumentParser(
        description="Train ML models for the Intelligent Firewall System")
    p.add_argument("--dataset",     type=str, default=None,
                   help="Path to dataset CSV (default: auto-generate synthetic)")
    p.add_argument("--model",       type=str, default="all",
                   choices=["lr", "svm", "rf", "ensemble", "all"],
                   help="Which model(s) to train")
    p.add_argument("--max_samples", type=int, default=None,
                   help="Cap number of training samples (useful for SVM speed)")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--no_plots",    action="store_true",
                   help="Skip plot generation")
    return p.parse_args()


def main():
    args = parse_args()

    banner = """
+==========================================================+
|   INTELLIGENT FIREWALL SYSTEM - ML Training Pipeline    |
+==========================================================+
"""
    print(banner)

    # -- 1. Data ------------------------------------------------------
    print("[ Step 1 ] Loading dataset ...")
    if args.dataset:
        df = load_dataset(args.dataset)
    elif os.path.isfile(DATASET_PATH):
        df = load_dataset(DATASET_PATH)
    else:
        print("  No dataset found. Generating synthetic data (50,000 records)...")
        df = generate(n_samples=50_000, seed=args.seed)

    train_df, test_df = split_dataset(df, seed=args.seed)

    if args.max_samples and len(train_df) > args.max_samples:
        train_df = train_df.sample(args.max_samples, random_state=args.seed)
        print(f"  Training capped at {args.max_samples:,} samples")

    # -- 2. Preprocessing ---------------------------------------------
    print("\n[ Step 2 ] Preprocessing ...")
    preprocessor = Preprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)
    X_test,  y_test  = preprocessor.transform(test_df)
    preprocessor.save(os.path.join(MODEL_DIR, "preprocessor.pkl"))
    print(f"  Feature count: {X_train.shape[1]}")

    # -- 3. Model training ---------------------------------------------
    print("\n[ Step 3 ] Training model(s) ...")
    models_to_train = {
        "lr":       LogisticRegressionModel,
        "svm":      SVMModel,
        "rf":       RandomForestModel,
        "ensemble": None,
    }
    if args.model == "all":
        selected = ["lr", "svm", "rf", "ensemble"]
    else:
        selected = [args.model]

    trained_models = {}
    for key in selected:
        if key == "ensemble":
            continue   # built after individual models
        print(f"\n  -- {key.upper()} --")
        mdl = models_to_train[key]()
        mdl.fit(X_train, y_train)
        mdl.save(MODEL_DIR)
        trained_models[key] = mdl

    if "ensemble" in selected:
        print("\n  -- ENSEMBLE --")
        base = [
            trained_models.get("lr",  LogisticRegressionModel().fit(X_train, y_train)),
            trained_models.get("svm", SVMModel().fit(X_train, y_train)),
            trained_models.get("rf",  RandomForestModel().fit(X_train, y_train)),
        ]
        ensemble = ModelEnsemble(models=base)
        trained_models["ensemble"] = ensemble

    # -- 4. Evaluation -------------------------------------------------
    print("\n[ Step 4 ] Evaluating ...")
    all_metrics  = {}
    y_true_dict  = {}
    y_pred_dict  = {}
    roc_results  = []

    display_names = {
        "lr":       "Logistic Regression",
        "svm":      "SVM",
        "rf":       "Random Forest",
        "ensemble": "Ensemble",
    }

    for key, mdl in trained_models.items():
        dname  = display_names[key]
        y_pred = mdl.predict(X_test)
        y_prob = mdl.predict_proba(X_test)
        m      = compute_metrics(y_test, y_pred, y_prob)
        print_metrics(m, dname)

        all_metrics[dname] = m
        y_true_dict[dname] = y_test
        y_pred_dict[dname] = y_pred
        roc_results.append({"name": dname,
                             "y_true":  y_test,
                             "y_proba": y_prob})

        if not args.no_plots:
            plot_confusion_matrix(y_test, y_pred, dname, PLOT_DIR)

    # -- 5. Plots ------------------------------------------------------
    if not args.no_plots and roc_results:
        print("\n[ Step 5 ] Generating plots ...")
        plot_roc_curves(roc_results, PLOT_DIR)
        plot_model_comparison(all_metrics, PLOT_DIR)

        if "rf" in trained_models:
            fi = trained_models["rf"].feature_importances(
                preprocessor.feature_names)
            plot_feature_importance(fi, "Random Forest", top_n=20, save_dir=PLOT_DIR)
        elif "lr" in trained_models:
            fi = trained_models["lr"].get_coefficients(
                preprocessor.feature_names)
            plot_feature_importance(fi, "Logistic Regression",
                                    top_n=20, save_dir=PLOT_DIR)

    # -- 6. Report -----------------------------------------------------
    print("\n[ Step 6 ] Saving evaluation report ...")
    save_report(all_metrics, y_true_dict, y_pred_dict, REPORT_DIR)

    print("\n+==========================================================+")
    print("|                  Training Complete OK                    |")
    print("+==========================================================+")
    print(f"  Models    -> {MODEL_DIR}/")
    print(f"  Plots     -> {PLOT_DIR}/")
    print(f"  Report    -> {REPORT_DIR}/evaluation_report.txt\n")

    return trained_models, preprocessor


if __name__ == "__main__":
    main()
