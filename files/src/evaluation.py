"""Leave-One-Subject-Out evaluation. Each fold trains ONLY on the other subjects;
the scaler is fitted on the training fold only (no test-subject information leaks)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler


def _metrics(y_true, y_pred, labels):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": p, "recall_macro": r, "f1_macro": f}


def leave_one_subject_out(df, feature_cols, label_col, subject_col, model_builder):
    class_labels = sorted(df[label_col].unique())
    rows, all_true, all_pred = [], [], []
    for subj in sorted(df[subject_col].unique()):
        train, test = df[df[subject_col] != subj], df[df[subject_col] == subj]
        assert subj not in set(train[subject_col]), "subject leakage"
        if train[label_col].nunique() < 2 or test.empty:
            print(f"[WARN] LOSO fold {subj} skipped (insufficient data)")
            continue
        scaler = StandardScaler().fit(train[feature_cols].values)
        model = model_builder()
        model.fit(scaler.transform(train[feature_cols].values), train[label_col].values)
        pred = model.predict(scaler.transform(test[feature_cols].values))
        true = test[label_col].values
        present = sorted(set(true) | set(pred))
        rows.append({"subject": subj, "n_test": len(test), **_metrics(true, pred, present)})
        all_true.extend(true)
        all_pred.extend(pred)

    per_subject = pd.DataFrame(rows).round(4)
    y_true, y_pred = np.array(all_true), np.array(all_pred)
    overall = {}
    if len(y_true):
        overall = {**_metrics(y_true, y_pred, class_labels), "n_trials": len(y_true),
                   "n_folds": len(rows),
                   "mean_subject_accuracy": float(per_subject["accuracy"].mean()),
                   "std_subject_accuracy": float(per_subject["accuracy"].std(ddof=0))}
        overall = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in overall.items()}
    return per_subject, overall, y_true, y_pred, class_labels


def compute_confusion_matrix(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=pd.Index(labels, name="true"),
                        columns=pd.Index(labels, name="predicted"))


def compute_per_class_metrics(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"class": labels, "precision": p, "recall": r, "f1": f, "support": s}).round(4)


def fit_full_model_for_importance(df, feature_cols, label_col, model_builder):
    """Fit on ALL labelled trials. Used ONLY to report feature importance, never for accuracy."""
    model = model_builder()
    model.fit(df[feature_cols].values, df[label_col].values)
    return model


def get_feature_importance(model, feature_cols):
    if not hasattr(model, "feature_importances_"):
        return None
    s = pd.Series(model.feature_importances_, index=pd.Index(feature_cols, name="feature"))
    return s.sort_values(ascending=False)
