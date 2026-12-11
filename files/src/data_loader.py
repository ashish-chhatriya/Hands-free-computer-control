"""Load DATASET/S1..S6/{EOG,ControlSignal,TargetGA}.mat.

Normalised output shapes:
    EOG            (2, N)  row 0 = horizontal, row 1 = vertical
    ControlSignal  (N,)    int, 1=forward saccade, 2=return saccade, 3=blink
    TargetGA       (M, 2)  columns = horizontal / vertical target angle (deg)
"""
import os
import numpy as np
from scipy.io import loadmat

SUBJECTS = ["S1", "S2", "S3", "S4", "S5", "S6"]


def read_mat_variable(path, name):
    """Return variable `name` from a .mat file (falls back to the only variable)."""
    try:
        mat = loadmat(path)
    except NotImplementedError as exc:
        raise RuntimeError(f"{path} is a MATLAB v7.3 (HDF5) file; scipy cannot read it. "
                           f"Re-save it with -v7 or read it with h5py.") from exc
    keys = [k for k in mat if not k.startswith("__")]
    for k in keys:
        if k.lower() == name.lower():
            return mat[k]
    if len(keys) == 1:
        return mat[keys[0]]
    raise KeyError(f"'{name}' not found in {path}; variables present: {keys}")


def load_subject(subject, data_path="DATASET/"):
    folder = os.path.join(data_path, subject)
    eog = np.asarray(read_mat_variable(os.path.join(folder, "EOG.mat"), "EOG"), dtype=float)
    control = np.asarray(read_mat_variable(os.path.join(folder, "ControlSignal.mat"), "ControlSignal"))
    target = np.asarray(read_mat_variable(os.path.join(folder, "TargetGA.mat"), "TargetGA"), dtype=float)

    if eog.ndim != 2 or 2 not in eog.shape:
        raise ValueError(f"{subject}: unexpected EOG shape {eog.shape}, expected (2, N)")
    if eog.shape[0] != 2:
        eog = eog.T
    if target.ndim != 2 or 2 not in target.shape:
        raise ValueError(f"{subject}: unexpected TargetGA shape {target.shape}, expected (M, 2)")
    if target.shape[1] != 2:
        target = target.T
    control = np.nan_to_num(control.astype(float).ravel()).astype(int)
    if len(control) != eog.shape[1]:
        raise ValueError(f"{subject}: ControlSignal length {len(control)} != EOG samples {eog.shape[1]}")

    return {"subject": subject, "EOG": eog, "ControlSignal": control, "TargetGA": target,
            "horizontal_eog": eog[0], "vertical_eog": eog[1]}


def load_all_subjects(subjects=SUBJECTS, data_path="DATASET/"):
    """Load every subject that can be read; skipped subjects are reported."""
    out = {}
    for s in subjects:
        try:
            out[s] = load_subject(s, data_path)
        except Exception as e:  # missing folder, bad shape, ...
            print(f"[WARN] Could not load {s}: {e}")
    return out
