"""
app.py - Intelligent Firewall System Web Dashboard
Run:  python app.py
Open: http://localhost:5000
"""

import os, sys, json, time, threading, queue
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import (Flask, render_template, request, jsonify,
                   send_from_directory, Response, stream_with_context)
import numpy as np, pandas as pd

app = Flask(__name__)

# -- Use absolute paths so the app works from any working directory ---------
BASE_DIR    = Path(__file__).resolve().parent
UPLOAD_DIR  = BASE_DIR / "data" / "raw"
SYNTH_PATH  = BASE_DIR / "data" / "processed" / "network_traffic.csv"
MODEL_DIR   = BASE_DIR / "outputs" / "models"
PLOT_DIR    = BASE_DIR / "outputs" / "plots"
REPORT_DIR  = BASE_DIR / "outputs" / "reports"
STATIC_PLOT = BASE_DIR / "static" / "plots"

for d in [UPLOAD_DIR, MODEL_DIR, PLOT_DIR, REPORT_DIR, STATIC_PLOT,
          BASE_DIR / "data" / "processed"]:
    d.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024   # 2 GB

# -- Global state ----------------------------------------------------------
training_state = {
    "status": "idle", "progress": 0,
    "log": [], "results": {},
}
log_queue: queue.Queue = queue.Queue()


def push_log(msg: str, level: str = "info"):
    entry = {"msg": msg, "level": level, "t": time.strftime("%H:%M:%S")}
    training_state["log"].append(entry)
    log_queue.put(entry)


# -- Training thread -------------------------------------------------------
def run_training(dataset_path: str, model_choice: str,
                 max_samples, dataset_name: str):
    try:
        training_state.update({"status":"training","progress":5,"log":[],"results":{}})
        push_log(f"Loading: {Path(dataset_path).name}", "info")

        from src.preprocessing import load_dataset, Preprocessor, split_dataset
        from src.models        import (LogisticRegressionModel, SVMModel,
                                       RandomForestModel, ModelEnsemble)
        from src.evaluator     import (compute_metrics, plot_confusion_matrix,
                                       plot_roc_curves, plot_feature_importance,
                                       plot_model_comparison, save_report)
        import shutil

        # Normalise path (handles Windows backslashes)
        dataset_path = str(Path(dataset_path).resolve())

        df = load_dataset(dataset_path, dataset_name)
        attack_rate = df["label"].mean()
        push_log(f"Loaded {len(df):,} rows | attack {attack_rate*100:.1f}%", "success")

        # Guard: stop if no attack samples at all
        if attack_rate == 0.0:
            push_log("ERROR: This file has 0% attack traffic - all rows are BENIGN.", "error")
            push_log("The Monday CIC-IDS file contains no attacks by design.", "error")
            push_log("Use Tuesday / Wednesday / Thursday / Friday files instead.", "warn")
            training_state.update({"status": "error", "progress": 0})
            return
        if df["label"].nunique() < 2:
            push_log("ERROR: Only 1 class in labels. Need both normal + attack rows.", "error")
            training_state.update({"status": "error", "progress": 0})
            return

        training_state["progress"] = 15

        train_df, test_df = split_dataset(df)
        if max_samples and len(train_df) > int(max_samples):
            train_df = train_df.sample(int(max_samples), random_state=42)
            push_log(f"Capped training at {int(max_samples):,} samples", "warn")

        push_log("Preprocessing features...", "info")
        prep = Preprocessor()
        X_tr, y_tr = prep.fit_transform(train_df)
        X_te, y_te = prep.transform(test_df)
        prep.save(str(MODEL_DIR / "preprocessor.pkl"))
        push_log(f"Features ready: {X_tr.shape[1]} columns", "success")
        training_state["progress"] = 25

        # Build model list
        models_to_run = []
        if model_choice in ("all","lr"):  models_to_run.append(("Logistic Regression", LogisticRegressionModel()))
        if model_choice in ("all","svm"): models_to_run.append(("SVM", SVMModel()))
        if model_choice in ("all","rf"):  models_to_run.append(("Random Forest", RandomForestModel()))

        trained = []
        for i, (name, mdl) in enumerate(models_to_run):
            push_log(f"Training {name}...", "info")
            mdl.fit(X_tr, y_tr)
            mdl.save(str(MODEL_DIR))
            push_log(f"{name} trained OK", "success")
            trained.append((name, mdl))
            training_state["progress"] = 25 + int(45 * (i+1) / max(len(models_to_run),1))

        if model_choice == "all" and len(trained) == 3:
            push_log("Building Ensemble...", "info")
            ens = ModelEnsemble(models=[m for _, m in trained])
            trained.append(("Ensemble", ens))
            push_log("Ensemble ready OK", "success")

        training_state["progress"] = 72
        push_log("Evaluating models...", "info")

        all_metrics, y_true_d, y_pred_d, roc_results = {}, {}, {}, []
        for name, mdl in trained:
            y_pred = mdl.predict(X_te)
            y_prob = mdl.predict_proba(X_te)
            m      = compute_metrics(y_te, y_pred, y_prob)
            push_log(f"{name}: Acc={m['accuracy']:.4f} F1={m['f1_score']:.4f} AUC={m.get('roc_auc',0):.4f}", "success")
            all_metrics[name] = m
            y_true_d[name]    = y_te
            y_pred_d[name]    = y_pred
            roc_results.append({"name":name,"y_true":y_te,"y_proba":y_prob})

        training_state["progress"] = 82
        push_log("Generating plots...", "info")

        confusion_plots = {}
        for name, mdl in trained:
            p = plot_confusion_matrix(y_true_d[name], y_pred_d[name], name, str(PLOT_DIR))
            dest = STATIC_PLOT / Path(p).name
            shutil.copy(p, dest)
            confusion_plots[name] = f"/static/plots/{Path(p).name}"

        for src_path, dest_name in [
            (plot_roc_curves(roc_results, str(PLOT_DIR)),          "roc_curves.png"),
            (plot_model_comparison(all_metrics, str(PLOT_DIR)),    "model_comparison.png"),
        ]:
            shutil.copy(src_path, STATIC_PLOT / dest_name)

        rf_mdl = next((m for n,m in trained if "Random Forest" in n), None)
        lr_mdl = next((m for n,m in trained if "Logistic" in n), None)
        fi_key = "feature_importance_random_forest.png"
        if rf_mdl:
            fi  = rf_mdl.feature_importances(prep.feature_names)
            p   = plot_feature_importance(fi, "Random Forest", top_n=20, save_dir=str(PLOT_DIR))
            shutil.copy(p, STATIC_PLOT / fi_key)
        elif lr_mdl:
            fi_key = "feature_importance_logistic_regression.png"
            fi     = lr_mdl.get_coefficients(prep.feature_names)
            p      = plot_feature_importance(fi, "Logistic Regression", top_n=20, save_dir=str(PLOT_DIR))
            shutil.copy(p, STATIC_PLOT / fi_key)

        save_report(all_metrics, y_true_d, y_pred_d, str(REPORT_DIR))
        training_state["progress"] = 95

        push_log("Running firewall simulation...", "info")
        from src.firewall import FirewallEngine
        best_name, best_mdl = max(
            [(n,m) for n,m in trained if n != "Ensemble"],
            key=lambda x: all_metrics[x[0]].get("f1_score", 0),
            default=trained[0]
        )
        fw      = FirewallEngine(best_mdl, prep)
        sample  = test_df.sample(min(2000, len(test_df)), random_state=42)
        fw_df   = fw.simulate_traffic(sample, verbose=False)
        fw_stats= fw.get_stats()
        push_log(f"FW: {fw_stats.get('blocked',0):,} blocked | {fw_stats.get('allowed',0):,} allowed | {fw_stats.get('logged',0):,} flagged", "success")
        fw.export_log(str(BASE_DIR / "outputs" / "firewall_decisions.csv"))

        training_state["results"] = {
            "metrics":    {k: {mk: round(mv,4) for mk,mv in v.items()} for k,v in all_metrics.items()},
            "fw_stats":   fw_stats,
            "dataset":    Path(dataset_path).name,
            "n_features": X_tr.shape[1],
            "n_train":    len(train_df),
            "n_test":     len(test_df),
            "plots": {
                "roc":        "/static/plots/roc_curves.png",
                "comparison": "/static/plots/model_comparison.png",
                "feature_imp":f"/static/plots/{fi_key}",
                "confusion":  confusion_plots,
            },
        }
        training_state.update({"status":"done","progress":100})
        push_log("Training complete OK", "success")

    except Exception as e:
        import traceback
        training_state.update({"status":"error","progress":0})
        push_log(f"ERROR: {e}", "error")
        push_log(traceback.format_exc(), "error")


# -- Routes ----------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_dataset():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["file"]
    if not (f.filename.endswith(".csv") or f.filename.endswith(".txt")):
        return jsonify({"error": "Only CSV/TXT supported"}), 400
    save_path = UPLOAD_DIR / f.filename
    f.save(str(save_path))
    return jsonify({
        "success":  True,
        "filename": f.filename,
        "path":     save_path.as_posix(),    # always forward slashes
        "size_mb":  round(save_path.stat().st_size / 1e6, 1),
    })


@app.route("/api/files")
def list_files():
    files = []
    for fn in UPLOAD_DIR.iterdir():
        if fn.suffix in (".csv", ".txt"):
            files.append({
                "name":    fn.name,
                "size_mb": round(fn.stat().st_size / 1e6, 1),
                "path":    fn.as_posix(),    # forward slashes - safe in JS
            })
    if SYNTH_PATH.exists():
        files.append({
            "name":    "network_traffic.csv (synthetic)",
            "size_mb": round(SYNTH_PATH.stat().st_size / 1e6, 1),
            "path":    SYNTH_PATH.as_posix(),
        })
    return jsonify(files)


@app.route("/api/train", methods=["POST"])
def start_training():
    if training_state["status"] == "training":
        return jsonify({"error": "Training already in progress"}), 409
    data         = request.json or {}
    dataset_path = data.get("dataset_path", "")
    model        = data.get("model", "all")
    max_samples  = data.get("max_samples")
    dataset_name = data.get("dataset_name", "auto")

    if not dataset_path:
        if not SYNTH_PATH.exists():
            from data.generate_synthetic import generate
            generate(50_000, seed=42)
        dataset_path = str(SYNTH_PATH)
        dataset_name = "synthetic"

    # Always resolve to absolute path
    dataset_path = str(Path(dataset_path).resolve())

    if not Path(dataset_path).is_file():
        return jsonify({"error": f"File not found: {dataset_path}"}), 400

    threading.Thread(
        target=run_training,
        args=(dataset_path, model, max_samples, dataset_name),
        daemon=True,
    ).start()
    return jsonify({"success": True})


@app.route("/api/status")
def get_status():
    return jsonify({
        "status":   training_state["status"],
        "progress": training_state["progress"],
        "log":      training_state["log"][-50:],
        "results":  training_state["results"],
    })


@app.route("/api/stream")
def stream_logs():
    def generate():
        while True:
            try:
                entry = log_queue.get(timeout=30)
                yield f"data: {json.dumps(entry)}\n\n"
            except queue.Empty:
                yield 'data: {"ping":true}\n\n'
    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


@app.route("/api/inspect", methods=["POST"])
def inspect_packet():
    try:
        from src.preprocessing import Preprocessor
        from src.models        import RandomForestModel, LogisticRegressionModel
        from src.firewall      import FirewallEngine

        prep = Preprocessor.load(str(MODEL_DIR / "preprocessor.pkl"))
        try:
            mdl = RandomForestModel(); mdl.load(str(MODEL_DIR))
        except Exception:
            mdl = LogisticRegressionModel(); mdl.load(str(MODEL_DIR))

        data = request.json or {}
        defaults = {
            "duration":0,"protocol_type":"tcp","service":"http","flag":"SF",
            "src_bytes":0,"dst_bytes":0,"land":0,"wrong_fragment":0,"urgent":0,
            "hot":0,"num_failed_logins":0,"logged_in":0,"num_compromised":0,
            "root_shell":0,"su_attempted":0,"num_root":0,"num_file_creations":0,
            "num_shells":0,"num_access_files":0,"num_outbound_cmds":0,
            "is_host_login":0,"is_guest_login":0,"count":1,"srv_count":1,
            "serror_rate":0.0,"srv_serror_rate":0.0,"rerror_rate":0.0,
            "srv_rerror_rate":0.0,"same_srv_rate":1.0,"diff_srv_rate":0.0,
            "srv_diff_host_rate":0.0,"dst_host_count":1,"dst_host_srv_count":1,
            "dst_host_same_srv_rate":1.0,"dst_host_diff_srv_rate":0.0,
            "dst_host_same_src_port_rate":0.5,"dst_host_srv_diff_host_rate":0.0,
            "dst_host_serror_rate":0.0,"dst_host_srv_serror_rate":0.0,
            "dst_host_rerror_rate":0.0,"dst_host_srv_rerror_rate":0.0,
        }
        defaults.update(data.get("features", {}))
        record    = pd.DataFrame([defaults])
        fw        = FirewallEngine(mdl, prep)
        decisions = fw.inspect(record,
                               source_ip=data.get("src_ip","?"),
                               dest_ip=data.get("dst_ip","?"))
        d = decisions[0]
        return jsonify({"action":d.action,"attack_proba":d.attack_proba,
                        "note":d.note,"source_ip":d.source_ip,"dest_ip":d.dest_ip})
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/generate_synthetic", methods=["POST"])
def generate_synthetic():
    try:
        from data.generate_synthetic import generate
        n = (request.json or {}).get("samples", 50000)
        generate(n_samples=n, seed=42)
        return jsonify({"success":True,"samples":n,"path":SYNTH_PATH.as_posix()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/static/plots/<path:filename>")
def serve_plot(filename):
    return send_from_directory(str(STATIC_PLOT), filename)

@app.route("/outputs/reports/<path:filename>")
def serve_report(filename):
    return send_from_directory(str(REPORT_DIR), filename)


if __name__ == "__main__":
    print("""
+==================================================+
|   Intelligent Firewall System - Web Dashboard   |
+==================================================╣
|   Open in browser:  http://localhost:5000        |
+==================================================+
""")
    app.run(debug=False, port=5000, threaded=True)
