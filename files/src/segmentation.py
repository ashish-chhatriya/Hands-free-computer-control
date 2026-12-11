"""Segment events from ControlSignal and match forward saccades to TargetGA rows.

Events are contiguous runs of ControlSignal == 1 (FORWARD), 2 (RETURN), 3 (BLINK).

TargetGA <-> event matching is only accepted when it is verified:
  1. STRUCTURE - the row count must fit one of these layouts (first fit wins):
       all_events     : rows == every event (fwd+ret+blink), row i <-> event i
       saccade_events : rows == forward+return events, row i <-> i-th saccade
       forward_nonzero: non-zero rows == forward events, k-th <-> k-th forward
     For the first two, every forward row must be non-zero and every return row [0,0].
  2. SIGNAL - EOG deflection sign during each forward event must agree with the sign of
     its target angle (per-axis polarity fitted per subject). Subject-level agreement must
     be >= MIN_SIGN_AGREEMENT. Events are NOT dropped individually on this check
     (that would bias evaluation); it only accepts/rejects the subject's matching.
If verification fails, no labels are created for that subject and the reason is reported.
"""
import numpy as np
from scipy.stats import spearmanr
from src.labels import THRESHOLD, label_from_target

EVENT_NAMES = {1: "FORWARD", 2: "RETURN", 3: "BLINK"}
MIN_SIGN_AGREEMENT = 0.70
MIN_SIGN_ITEMS = 10


def find_control_runs(control):
    changes = np.where(np.diff(control) != 0)[0] + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(control)]
    return [(int(s), int(e), int(control[s])) for s, e in zip(starts, ends) if control[s] in EVENT_NAMES]


def _deflection(x):
    if x is None or len(x) < 2:
        return np.nan
    q = max(1, len(x) // 5)
    return float(np.mean(x[-q:]) - np.mean(x[:q]))


def _layout_rows(events, tg, zero):
    """Yield (layout_name, {event_index: row_index} for forward events, structure_ok, note)."""
    fwd = [i for i, e in enumerate(events) if e["event_code"] == 1]
    sacc = [i for i, e in enumerate(events) if e["event_code"] in (1, 2)]
    for name, idx in (("all_events", list(range(len(events)))), ("saccade_events", sacc)):
        if tg.shape[0] != len(idx):
            yield name, None, False, f"{tg.shape[0]} rows != {len(idx)} events"
            continue
        bad = sum(1 for r, i in enumerate(idx)
                  if (events[i]["event_code"] == 1 and zero[r]) or (events[i]["event_code"] == 2 and not zero[r]))
        yield name, {i: r for r, i in enumerate(idx) if events[i]["event_code"] == 1}, bad == 0, \
            f"{bad} rows violate forward=non-zero / return=[0,0]"
    nz = np.flatnonzero(~zero)
    if len(nz) == len(fwd):
        yield "forward_nonzero", dict(zip(fwd, nz.tolist())), True, ""
    else:
        yield "forward_nonzero", None, False, f"{len(nz)} non-zero rows != {len(fwd)} forward events"


def match_forward_targets(events, target_ga, threshold=THRESHOLD, min_sign_agreement=MIN_SIGN_AGREEMENT):
    """Annotate events in place (target_h/v, target_row, target_matched, ...). Returns a report dict."""
    tg = np.asarray(target_ga, dtype=float)
    zero = np.isclose(tg[:, 0], 0) & np.isclose(tg[:, 1], 0)
    for e in events:
        e.update(target_h=np.nan, target_v=np.nan, target_row=-1, target_matched=False,
                 defl_h=np.nan, defl_v=np.nan, sign_ok_h=np.nan, sign_ok_v=np.nan)
    n_fwd = sum(e["event_code"] == 1 for e in events)
    report = {"layout": "none", "verified": False, "n_events": len(events), "n_forward": n_fwd,
              "n_target_rows": int(tg.shape[0]), "n_nonzero_target_rows": int((~zero).sum()),
              "sign_agreement": np.nan, "spearman_h": np.nan, "spearman_v": np.nan, "detail": ""}

    attempts, chosen = [], None
    for name, mapping, ok, note in _layout_rows(events, tg, zero):
        attempts.append(f"{name}: {'OK' if ok else 'rejected (' + note + ')'}")
        if ok:
            chosen = (name, mapping)
            break
    if chosen is None:
        report["detail"] = "; ".join(attempts)
        return report

    name, mapping = chosen
    idx = sorted(mapping)
    th = np.array([tg[mapping[i], 0] for i in idx])
    tv = np.array([tg[mapping[i], 1] for i in idx])
    for k, i in enumerate(idx):
        ev = events[i]
        ev["target_h"], ev["target_v"], ev["target_row"] = th[k], tv[k], mapping[i]
        ev["defl_h"] = _deflection(ev["h_proc"] if ev["h_proc"] is not None else ev["h_raw"])
        ev["defl_v"] = _deflection(ev["v_proc"] if ev["v_proc"] is not None else ev["v_raw"])

    agree = []
    for ax, tgt in (("h", th), ("v", tv)):
        d = np.array([events[i][f"defl_{ax}"] for i in idx])
        m = (np.abs(tgt) > threshold) & np.isfinite(d)
        if m.sum() < 5 or np.unique(np.sign(tgt[m])).size < 2:
            continue
        rho = spearmanr(tgt[m], d[m]).correlation
        polarity = -1.0 if (np.isfinite(rho) and rho < 0) else 1.0
        ok = (np.sign(d[m]) * polarity == np.sign(tgt[m])).astype(float)
        report[f"spearman_{ax}"] = float(rho)
        agree.extend(ok.tolist())
        for i, o in zip(np.array(idx)[m], ok):
            events[i][f"sign_ok_{ax}"] = float(o)

    if len(agree) >= MIN_SIGN_ITEMS:
        report["sign_agreement"] = float(np.mean(agree))
        verified = report["sign_agreement"] >= min_sign_agreement
        report["detail"] = f"{'; '.join(attempts)}; EOG sign agreement {report['sign_agreement']:.3f}"
        if not verified:
            report["detail"] += f" < {min_sign_agreement} -> matching REJECTED"
    else:
        verified = True
        report["detail"] = f"{'; '.join(attempts)}; sign check skipped (too few off-centre targets)"

    report["layout"], report["verified"] = name, verified
    for i in idx:
        events[i]["target_matched"] = verified
    return report


def segment_events(sdata, fs=256, threshold=THRESHOLD):
    """Segment one subject into events; stores the matching report in sdata['target_match_report']."""
    control = sdata["ControlSignal"]
    h_proc, v_proc = sdata.get("horizontal_eog_proc"), sdata.get("vertical_eog_proc")
    events = []
    for trial_id, (s, e, code) in enumerate(find_control_runs(control)):
        events.append({
            "subject": sdata["subject"], "trial_id": trial_id,
            "event_id": f"{sdata['subject']}_{trial_id}",
            "event_code": code, "event_type": EVENT_NAMES[code],
            "start_sample": s, "end_sample": e, "n_samples": e - s, "duration_s": (e - s) / fs,
            "h_raw": sdata["horizontal_eog"][s:e], "v_raw": sdata["vertical_eog"][s:e],
            "h_proc": None if h_proc is None else h_proc[s:e],
            "v_proc": None if v_proc is None else v_proc[s:e],
        })
    report = match_forward_targets(events, sdata["TargetGA"], threshold=threshold)
    report["subject"] = sdata["subject"]
    sdata["target_match_report"] = report
    return events


def segment_all_subjects(all_subject_data, fs=256, threshold=THRESHOLD):
    all_events = []
    for subject, sdata in all_subject_data.items():
        ev = segment_events(sdata, fs=fs, threshold=threshold)
        r = sdata["target_match_report"]
        print(f"[SEGMENT] {subject}: {len(ev)} events ({r['n_forward']} forward) | "
              f"TargetGA rows={r['n_target_rows']} | layout={r['layout']} | verified={r['verified']}")
        if not r["verified"]:
            print(f"          [WARN] target matching NOT verified: {r['detail']}")
        all_events.extend(ev)
    return all_events
