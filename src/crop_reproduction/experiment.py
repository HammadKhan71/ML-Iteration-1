from __future__ import annotations
import json, logging, pathlib, platform, sys, time
from datetime import datetime, timezone
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import yaml
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_curve, auc)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelBinarizer
from .data import (FEATURE_COLUMNS, TARGET_COLUMN,
                   audit_dataset, get_X_y, load_dataset, sorted_class_names)
from .models import get_all_models

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Paper reference values (Sawant et al. 2026, Table in Section 4.5)
# ------------------------------------------------------------------
PAPER_RESULTS = {
    "EGNB":             {"accuracy": 99.55, "precision": 99.56, "recall": 99.55, "f1": 99.54},
    "RandomForest":     {"accuracy": 99.32, "precision": None,  "recall": None,  "f1": None},
    "Bagging":          {"accuracy": 99.09, "precision": 99.12, "recall": 99.09, "f1": 99.09},
    "GradientBoosting": {"accuracy": 98.18, "precision": None,  "recall": None,  "f1": 98.19},
    "DecisionTree":     {"accuracy": None,  "precision": None,  "recall": None,  "f1": None},
}


def _pct(val):
    return round(float(val) * 100.0, 4)


def _metrics_dict(y_true, y_pred, prefix=""):
    return {
        prefix + "accuracy":           _pct(accuracy_score(y_true, y_pred)),
        prefix + "precision_macro":    _pct(precision_score(y_true, y_pred, average="macro",    zero_division=0)),
        prefix + "recall_macro":       _pct(recall_score(   y_true, y_pred, average="macro",    zero_division=0)),
        prefix + "f1_macro":           _pct(f1_score(       y_true, y_pred, average="macro",    zero_division=0)),
        prefix + "precision_weighted": _pct(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        prefix + "recall_weighted":    _pct(recall_score(   y_true, y_pred, average="weighted", zero_division=0)),
        prefix + "f1_weighted":        _pct(f1_score(       y_true, y_pred, average="weighted", zero_division=0)),
    }


class CropExperiment:
    """End-to-end reproducible experiment matching Sawant et al. (2026)."""

    def __init__(self, cfg_path, csv_path):
        self.cfg_path   = pathlib.Path(cfg_path)
        self.csv_path   = pathlib.Path(csv_path)
        self.cfg        = self._load_cfg()
        self.seed       = self.cfg["random_seed"]
        self.test_size  = self.cfg["test_size"]
        self.n_folds    = self.cfg["cross_validation"]["folds"]
        self.output_dir = pathlib.Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir  = pathlib.Path("models")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._run_id    = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._manifest  = {
            "run_id":          self._run_id,
            "timestamp_utc":   datetime.now(timezone.utc).isoformat(),
            "python_version":  sys.version,
            "platform":        platform.platform(),
            "sklearn_version": sklearn.__version__,
            "numpy_version":   np.__version__,
            "pandas_version":  pd.__version__,
            "config":          self.cfg,
            "csv_path":        str(self.csv_path),
        }

    def _load_cfg(self):
        with open(self.cfg_path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    # ------------------------------------------------------------------
    # Step 1: Load, audit, split
    # ------------------------------------------------------------------
    def prepare_data(self):
        print("\n[1/4] LOADING AND AUDITING DATASET")
        df = load_dataset(self.csv_path)
        self._audit = audit_dataset(df, self.csv_path, self.output_dir / "data_audit.json")
        X, y = get_X_y(df)
        self.class_names = sorted_class_names(y)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=self.seed)
        logger.info("Split: %d train, %d test (seed=%d)", len(self.X_train), len(self.X_test), self.seed)
        print("  Train rows: %d  |  Test rows: %d  |  Seed: %d" % (
              len(self.X_train), len(self.X_test), self.seed))
        self._manifest["split"] = {
            "train_rows": len(self.X_train), "test_rows": len(self.X_test),
            "test_size": self.test_size, "random_seed": self.seed,
            "train_class_counts": self.y_train.value_counts().to_dict(),
            "test_class_counts":  self.y_test.value_counts().to_dict(),
        }
        with open(self.output_dir / "split_indices.json", "w") as fh:
            json.dump({"train_indices": self.X_train.index.tolist(),
                       "test_indices":  self.X_test.index.tolist()}, fh)
        self._plot_class_distribution(y)

    # ------------------------------------------------------------------
    # Step 2: 5-fold CV on training set
    # ------------------------------------------------------------------
    def run_cross_validation(self):
        print("\n[2/4] %d-FOLD STRATIFIED CROSS-VALIDATION (training set only)" % self.n_folds)
        models = get_all_models(self.cfg)
        cv = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        self.cv_results = {}
        for name, model in models.items():
            t0 = time.time()
            print("  CV: %-20s ..." % name, end="", flush=True)
            scores = cross_validate(
                model, self.X_train, self.y_train, cv=cv,
                scoring=["accuracy", "f1_macro", "precision_macro", "recall_macro"],
                return_train_score=False, n_jobs=-1)
            elapsed = time.time() - t0
            cv_res = {}
            for m in ["accuracy", "f1_macro", "precision_macro", "recall_macro"]:
                raw = scores["test_" + m]
                cv_res[m + "_mean"] = _pct(raw.mean())
                cv_res[m + "_std"]  = _pct(raw.std())
            cv_res["elapsed_s"] = round(elapsed, 2)
            self.cv_results[name] = cv_res
            print("  acc=%.2f%% +/-%.2f%%  [%.1fs]" % (
                  cv_res["accuracy_mean"], cv_res["accuracy_std"], elapsed))
        self._manifest["cross_validation"] = self.cv_results
        return self.cv_results

    # ------------------------------------------------------------------
    # Step 3: Fit on full train, evaluate on held-out test
    # ------------------------------------------------------------------
    def run_test_evaluation(self):
        print("\n[3/4] TRAINING ON FULL TRAINING SET + HELD-OUT TEST EVALUATION")
        models = get_all_models(self.cfg)
        self.test_results  = {}
        self.fitted_models = {}
        self.predictions   = {}
        for name, model in models.items():
            t0 = time.time()
            print("  Fitting %-20s ..." % name, end="", flush=True)
            model.fit(self.X_train, self.y_train)
            y_pred  = model.predict(self.X_test)
            elapsed = time.time() - t0
            m = _metrics_dict(self.y_test, y_pred)
            m["elapsed_s"] = round(elapsed, 2)
            self.test_results[name]  = m
            self.fitted_models[name] = model
            self.predictions[name]   = y_pred
            joblib.dump(model, self.model_dir / (name + ".joblib"))
            print("  acc=%.2f%%  macro-F1=%.2f%%  [%.1fs]" % (
                  m["accuracy"], m["f1_macro"], elapsed))
        self._manifest["test_evaluation"] = self.test_results
        preds_df = pd.DataFrame(
            {"y_true": self.y_test.values,
             **{"y_pred_" + n: p for n, p in self.predictions.items()}})
        preds_df.to_csv(self.output_dir / "predictions.csv", index=False)
        return self.test_results

    # ------------------------------------------------------------------
    # Step 4: Generate all outputs
    # ------------------------------------------------------------------
    def generate_outputs(self):
        print("\n[4/4] GENERATING OUTPUTS")
        self._save_metrics_table()
        self._save_paper_comparison()
        self._plot_confusion_matrices()
        self._plot_roc_curves()
        self._plot_model_comparison_bar()
        self._plot_feature_analysis()
        self._save_manifest()
        print("\nAll outputs -> " + str(self.output_dir.resolve()))

    # ---- output helpers -----------------------------------------------

    def _save_metrics_table(self):
        rows = []
        for name, m in self.test_results.items():
            cv = self.cv_results.get(name, {})
            rows.append({
                "model":               name,
                "cv_accuracy_mean":    cv.get("accuracy_mean"),
                "cv_accuracy_std":     cv.get("accuracy_std"),
                "cv_f1_macro_mean":    cv.get("f1_macro_mean"),
                "cv_f1_macro_std":     cv.get("f1_macro_std"),
                "test_accuracy":       m.get("accuracy"),
                "test_prec_macro":     m.get("precision_macro"),
                "test_rec_macro":      m.get("recall_macro"),
                "test_f1_macro":       m.get("f1_macro"),
                "test_prec_weighted":  m.get("precision_weighted"),
                "test_rec_weighted":   m.get("recall_weighted"),
                "test_f1_weighted":    m.get("f1_weighted"),
            })
        df = pd.DataFrame(rows)
        path = self.output_dir / "metrics_table.csv"
        df.to_csv(path, index=False)
        print("  Saved: metrics_table.csv")
        print("\n  === RESULTS SUMMARY ===")
        cols = ["model","test_accuracy","test_prec_macro","test_rec_macro","test_f1_macro"]
        print(df[cols].to_string(index=False))

    def _save_paper_comparison(self):
        metrics_map = {
            "accuracy":  "test_accuracy",
            "precision": "test_prec_macro",
            "recall":    "test_rec_macro",
            "f1":        "test_f1_macro",
        }
        rows = []
        for model_name, paper_vals in PAPER_RESULTS.items():
            for metric_key, our_key in metrics_map.items():
                paper_val = paper_vals.get(metric_key)
                our_val   = self.test_results.get(model_name, {}).get(our_key)
                diff = None
                if paper_val is not None and our_val is not None:
                    diff = round(our_val - paper_val, 4)
                rows.append({
                    "model": model_name, "metric": metric_key,
                    "paper_value": paper_val, "our_value": our_val,
                    "diff_pp": diff,
                    "note": "macro avg; paper averaging convention unspecified for most models",
                })
        df = pd.DataFrame(rows)
        path = self.output_dir / "paper_comparison.csv"
        df.to_csv(path, index=False)
        print("  Saved: paper_comparison.csv")
        print("\n  === PAPER vs OUR RESULTS ===")
        print(df.to_string(index=False))

    def _plot_class_distribution(self, y):
        counts = y.value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(14, 5))
        counts.plot(kind="bar", ax=ax, color="#4CAF50", edgecolor="black", alpha=0.8)
        ax.set_title("Class Distribution - Crop Recommendation Dataset (2200 records, 22 classes)")
        ax.set_xlabel("Crop"); ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=45)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        fig.savefig(self.output_dir / "class_distribution.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: class_distribution.png")

    def _plot_confusion_matrices(self):
        for name in ["EGNB","RandomForest","Bagging","DecisionTree","GradientBoosting"]:
            if name not in self.predictions:
                continue
            y_pred = self.predictions[name]
            cm = confusion_matrix(self.y_test, y_pred, labels=self.class_names)
            fig, ax = plt.subplots(figsize=(16, 14))
            sns.heatmap(cm, annot=True, fmt="d",
                        xticklabels=self.class_names, yticklabels=self.class_names,
                        cmap="Blues", linewidths=0.5, ax=ax)
            acc = self.test_results[name]["accuracy"]
            ax.set_title("%s - Confusion Matrix (Test Set)  Accuracy: %.2f%%" % (name, acc))
            ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
            ax.tick_params(axis="x", rotation=45); ax.tick_params(axis="y", rotation=0)
            plt.tight_layout()
            fname = "confusion_matrix_" + name + ".png"
            fig.savefig(self.output_dir / fname, dpi=150, bbox_inches="tight"); plt.close(fig)
            print("  Saved: " + fname)
            report = classification_report(self.y_test, y_pred,
                labels=self.class_names, zero_division=0)
            rname = "classification_report_" + name + ".txt"
            with open(self.output_dir / rname, "w", encoding="utf-8") as fh:
                fh.write("Model: " + name + "\n")
                fh.write("Test accuracy: %.4f%%\n\n" % acc)
                fh.write(report)
            print("  Saved: " + rname)

    def _plot_roc_curves(self):
        name  = "EGNB"
        model = self.fitted_models.get(name)
        if model is None:
            return
        try:
            y_prob = model.predict_proba(self.X_test)
        except AttributeError:
            logger.warning("EGNB has no predict_proba; skipping ROC.")
            return
        lb = LabelBinarizer()
        lb.fit(self.class_names)
        y_bin = lb.transform(self.y_test)
        fig, ax = plt.subplots(figsize=(12, 9))
        auc_scores = {}
        colors = plt.cm.get_cmap("tab20")(np.linspace(0, 1, len(self.class_names)))
        for i, cls in enumerate(self.class_names):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            auc_val = auc(fpr, tpr)
            auc_scores[cls] = round(float(auc_val), 6)
            ax.plot(fpr, tpr, lw=1.5, color=colors[i],
                    label="%s (AUC=%.4f)" % (cls, auc_val))
        ax.plot([0,1],[0,1],"k--",lw=1)
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        mean_auc = float(np.mean(list(auc_scores.values())))
        ax.set_title("EGNB - One-vs-Rest ROC Curves (22 classes)  Mean AUC=%.4f" % mean_auc)
        ax.legend(loc="lower right", fontsize=7, ncol=2)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        plt.tight_layout()
        fig.savefig(self.output_dir / "roc_curves_EGNB.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: roc_curves_EGNB.png")
        auc_df = pd.DataFrame([{"class": c, "auc": v} for c, v in auc_scores.items()])
        auc_df.to_csv(self.output_dir / "roc_auc_per_class_EGNB.csv", index=False)
        self._manifest["roc_auc_egnb"] = auc_scores
        self._manifest["mean_auc_egnb"] = mean_auc

    def _plot_model_comparison_bar(self):
        order  = ["EGNB","RandomForest","Bagging","DecisionTree","GradientBoosting"]
        labels = ["EGNB","Random\nForest","Bagging","Decision\nTree","Gradient\nBoosting"]
        our_accs   = [self.test_results.get(m, {}).get("accuracy", 0) for m in order]
        paper_accs = [PAPER_RESULTS[m]["accuracy"] or 0 for m in order]
        x = np.arange(len(labels)); w = 0.35
        fig, ax = plt.subplots(figsize=(12, 6))
        b1 = ax.bar(x - w/2, our_accs,   w, label="Our Results",   color="#2196F3", alpha=0.85)
        b2 = ax.bar(x + w/2, paper_accs, w, label="Paper Results", color="#FF9800", alpha=0.85)
        ax.set_xlabel("Model"); ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("Model Accuracy: Our Results vs Sawant et al. (2026)")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylim([96, 100.5]); ax.legend()
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x()+bar.get_width()/2, h+0.05,
                        "%.2f" % h, ha="center", va="bottom", fontsize=8)
        plt.tight_layout()
        fig.savefig(self.output_dir / "model_comparison_bar.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: model_comparison_bar.png")

    def _plot_feature_analysis(self):
        # Correlation heatmap
        corr = self.X_train.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                    cmap="RdYlGn", center=0, square=True, linewidths=0.5, ax=ax)
        ax.set_title("Feature Correlation Matrix")
        plt.tight_layout()
        fig.savefig(self.output_dir / "feature_correlation.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: feature_correlation.png")
        # RF feature importance
        rf = self.fitted_models.get("RandomForest")
        if rf is not None:
            imp = pd.Series(rf.feature_importances_, index=FEATURE_COLUMNS).sort_values()
            fig, ax = plt.subplots(figsize=(8, 5))
            imp.plot(kind="barh", ax=ax, color="#2196F3", edgecolor="black", alpha=0.8)
            ax.set_title("Random Forest Feature Importances (Mean Decrease Impurity)")
            ax.set_xlabel("Importance")
            ax.xaxis.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            fig.savefig(self.output_dir / "rf_feature_importance.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print("  Saved: rf_feature_importance.png")

    def _save_manifest(self):
        models = get_all_models(self.cfg)
        self._manifest["model_params"] = {
            name: {k: str(v) for k, v in model.get_params().items()}
            for name, model in models.items()
        }
        path1 = self.output_dir / ("run_manifest_" + self._run_id + ".json")
        path2 = self.output_dir / "run_manifest_latest.json"
        for path in [path1, path2]:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self._manifest, fh, indent=2, default=str)
        print("  Saved: run_manifest_latest.json")

    # ------------------------------------------------------------------
    def run_all(self):
        print("=" * 60)
        print("CROP RECOMMENDATION - PHASE 1 EXPERIMENT")
        print("Seed: %d  |  Test size: %.2f" % (self.seed, self.test_size))
        print("Paper: Sawant et al. (2026) DOI:10.1007/s44163-026-00896-y")
        print("=" * 60)
        t0 = time.time()
        self.prepare_data()
        self.run_cross_validation()
        self.run_test_evaluation()
        self.generate_outputs()
        print("\n" + "="*60)
        print("EXPERIMENT COMPLETE  (%.1fs total)" % (time.time() - t0))
        print("="*60)
