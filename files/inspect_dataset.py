"""Print the real .mat structure and the forward-saccade <-> TargetGA alignment check.

Run first:  python inspect_dataset.py [DATASET/]
"""
import os
import sys
import numpy as np
from scipy.io import loadmat

from src.data_loader import SUBJECTS, load_subject
from src.preprocessing import preprocess_subject
from src.segmentation import segment_events

data_path = sys.argv[1] if len(sys.argv) > 1 else "DATASET/"

for s in SUBJECTS:
    print("=" * 70, f"\n{s}")
    for fname in ("EOG", "ControlSignal", "TargetGA"):
        path = os.path.join(data_path, s, fname + ".mat")
        try:
            mat = loadmat(path)
            for k, v in mat.items():
                if not k.startswith("__"):
                    print(f"  {fname}.mat  var '{k}'  shape={np.shape(v)}  dtype={np.asarray(v).dtype}")
        except Exception as e:
            print(f"  {fname}.mat  ERROR: {e}")
    try:
        d = preprocess_subject(load_subject(s, data_path))
    except Exception as e:
        print("  load failed:", e)
        continue
    ev = segment_events(d)
    r = d["target_match_report"]
    codes = np.array([e["event_code"] for e in ev])
    tg = d["TargetGA"]
    print(f"  samples={d['EOG'].shape[1]}  events: forward={np.sum(codes==1)} return={np.sum(codes==2)} "
          f"blink={np.sum(codes==3)}")
    print(f"  TargetGA rows={tg.shape[0]}  non-zero rows={r['n_nonzero_target_rows']}")
    print(f"  layout={r['layout']}  verified={r['verified']}  sign_agreement={r['sign_agreement']}  "
          f"spearman_h={r['spearman_h']}  spearman_v={r['spearman_v']}")
    print(f"  detail: {r['detail']}")
    print("  first 6 forward events -> matched target (h, v):",
          [(e["trial_id"], round(e["target_h"], 2), round(e["target_v"], 2)) for e in ev if e["event_code"] == 1][:6])
