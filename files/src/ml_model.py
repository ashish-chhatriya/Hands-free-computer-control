"""Classifiers and the (whitelisted) feature columns."""
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from src.features import FEATURE_COLUMNS


def build_random_forest():
    return RandomForestClassifier(n_estimators=200, random_state=42)


def build_svm():
    return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)


def build_extra_trees():
    return ExtraTreesClassifier(n_estimators=200, random_state=42)


def get_feature_columns(df):
    """Only the 16 EOG-derived columns; TargetGA/ControlSignal/subject columns can never enter."""
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    if not cols:
        raise ValueError("No EOG feature columns found in dataframe.")
    return cols
