"""Inspect the project's source API and subject MAT-file structures."""
import importlib
import inspect
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILES_DIR = PROJECT_ROOT / "files"
SRC_DIR = FILES_DIR / "src"
for directory in (PROJECT_ROOT, FILES_DIR, SRC_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from data_loader import SUBJECTS, load_all_subjects


for name in ("data_loader", "segmentation", "labels"):
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        print(f"[!] Could not import {name}: {exc}")
        continue
    print(f"\n===== {name} =====")
    for function_name, obj in inspect.getmembers(module, inspect.isfunction):
        if obj.__module__ == name:
            print(f"def {function_name}{inspect.signature(obj)}")
            doc = inspect.getdoc(obj)
            if doc:
                print("   ", doc.splitlines()[0])


def describe(key, value):
    if isinstance(value, np.ndarray):
        info = f"ndarray shape={value.shape} dtype={value.dtype}"
        if value.dtype.kind in "fiu" and value.size:
            info += (f" min={value.min():.4g} max={value.max():.4g}"
                     f" nonzero={np.count_nonzero(value)}")
        print(f"  {key}: {info}")
    else:
        print(f"  {key}: {type(value).__name__}")


dataset_root = PROJECT_ROOT / "DATASET"
for subject_index in range(1, 7):
    for filename in ("EOG.mat", "ControlSignal.mat", "TargetGA.mat"):
        path = dataset_root / f"S{subject_index}" / filename
        print(f"\n--- {path} ---")
        if not path.exists():
            print("  MISSING")
            continue
        try:
            mat = sio.loadmat(path)
        except NotImplementedError:
            print("  MATLAB v7.3 file")
            try:
                import h5py
                with h5py.File(path, "r") as mat:
                    for key, value in mat.items():
                        if not key.startswith("#"):
                            print(f"  {key}: HDF5 dataset shape={value.shape} dtype={value.dtype}")
            except ImportError:
                print("  h5py is not installed; cannot inspect this v7.3 file")
            except Exception as exc:
                print(f"  Could not inspect HDF5 file: {exc}")
            continue
        except Exception as exc:
            print(f"  Could not load file: {exc}")
            continue
        for key, value in mat.items():
            if not key.startswith("__"):
                describe(key, value)
                if key == "ControlSignal" and isinstance(value, np.ndarray):
                    values, counts = np.unique(value, return_counts=True)
                    print("    value counts:", dict(zip(values.tolist(), counts.tolist())))


loaded_subjects = load_all_subjects(SUBJECTS, str(dataset_root))
print("\n===== loader return value =====")
print("type:", type(loaded_subjects).__name__)
print("subjects:", list(loaded_subjects))
for subject, data in loaded_subjects.items():
    print(f"{subject}: {type(data).__name__}, keys={list(data)}, "
          f"EOG={data['EOG'].shape}, ControlSignal={data['ControlSignal'].shape}, "
          f"TargetGA={data['TargetGA'].shape}")


try:
    control_mat = sio.loadmat(dataset_root / "S1" / "ControlSignal.mat")
    target_mat = sio.loadmat(dataset_root / "S1" / "TargetGA.mat")
    for data, label in ((control_mat, "ControlSignal"), (target_mat, "TargetGA")):
        for key, value in data.items():
            if not key.startswith("__") and isinstance(value, np.ndarray):
                print(f"\n{label}.{key} unique (first 20):", np.unique(value)[:20])
    print("\nTargetGA first 10 rows:\n", next(
        value for key, value in target_mat.items() if not key.startswith("__")
    )[:10])
except Exception as exc:
    print("S1 detail check failed:", exc)
