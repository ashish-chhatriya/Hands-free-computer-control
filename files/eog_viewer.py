"""Interactive browser viewer for raw EOG events and supplied labels."""
import threading
import webbrowser

import numpy as np
from dash import Dash, Input, Output, dcc, html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ORDER = ["UP", "DOWN", "LEFT", "RIGHT", "UNCLASSIFIED"]
VERTICAL = {"UP", "DOWN"}
PALETTE = ["#08306b", "#b30000", "#00600f", "#6a0dad", "#b35900", "#006d77"]


def events_from_predictions(eog, fs, segments, predicted, subject="S?", confidences=None,
                            reference=None, pair_ids=None, roles=None):
    """Slice raw ``(2, N)`` EOG into events; labels may be None for returns."""
    eog = np.asarray(eog, dtype=float)
    if eog.ndim != 2 or 2 not in eog.shape:
        raise ValueError(f"Expected EOG shape (2, N) or (N, 2), got {eog.shape}")
    if eog.shape[0] != 2:
        eog = eog.T
    if not (len(segments) == len(predicted)):
        raise ValueError("segments and predicted must have equal lengths")
    forward_predictions = {}
    if pair_ids is not None and roles is not None:
        for pair_id, role, label in zip(pair_ids, roles, predicted):
            if str(role).upper() == "FORWARD" and label is not None:
                forward_predictions[pair_id] = str(label).upper()
    events = []
    for i, ((start, end), label) in enumerate(zip(segments, predicted)):
        start, end = int(start), int(end)
        if start < 0 or end > eog.shape[1] or end - start < 5:
            continue
        role = str(roles[i]).upper() if roles is not None and roles[i] is not None else None
        pair_id = pair_ids[i] if pair_ids is not None else None
        direction = "UNCLASSIFIED" if label is None or role == "RETURN" else str(label).upper()
        events.append({
            "subject": str(subject), "idx": i, "fs": float(fs), "direction": direction,
            "h": eog[0, start:end].copy(), "v": eog[1, start:end].copy(),
            "conf": confidences[i] if confidences is not None else None,
            "truth": reference[i] if reference is not None else None,
            "pair": pair_id, "role": role, "paired_fwd": forward_predictions.get(pair_id),
        })
    return events


def _empty(message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def build_app(events, labels_are="ML-predicted"):
    evs = list(events)
    subjects = sorted({str(e["subject"]) for e in evs})
    present = {str(e["direction"]).upper() for e in evs}
    directions = [d for d in ORDER if d in present]
    colors = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(subjects)}

    def update_figure(selection, direction, view):
        if selection is None:
            return _empty("Select a sample above to plot")
        pool = [e for e in evs if selection == "compiled" or str(e["subject"]) == selection]
        selected = [e for e in pool if str(e["direction"]).upper() == direction]
        if not selected:
            return _empty(f"No {direction} events for {selection}")
        channels = (["v"] if direction in VERTICAL else ["h"]) if view == "relevant" and direction != "UNCLASSIFIED" else ["h", "v"]
        names = {"h": "Horizontal EOG (raw)", "v": "Vertical EOG (raw)"}
        fig = make_subplots(rows=len(channels), cols=1, shared_xaxes=True,
                            subplot_titles=[names[c] for c in channels])
        for n, event in enumerate(selected):
            subject = str(event["subject"])
            t = np.arange(len(event["h"])) / event["fs"]
            info = f"{subject} event {event['idx']} — {event['direction']}"
            if event.get("pair") is not None:
                info += f" | pair {event['pair']}"
            if event.get("role"):
                info += f" | {event['role']}"
            if event["direction"] == "UNCLASSIFIED" and event.get("paired_fwd"):
                info += f" | paired forward predicted {event['paired_fwd']}"
            if event.get("conf") is not None:
                info += f" | confidence {float(event['conf']):.1%} (uncalibrated)"
            for row, channel in enumerate(channels, 1):
                fig.add_trace(go.Scattergl(x=t, y=event[channel], mode="lines",
                    line={"color": colors[subject], "width": 1.8}, opacity=.9,
                    name=subject, legendgroup=subject, showlegend=(row == 1 and n == 0),
                    text=info, hovertemplate="%{text}<br>t=%{x:.3f} s<br>%{y:.4g}<extra></extra>"),
                    row=row, col=1)
                values = [e[channel] for e in pool if len(e[channel])]
                if values:
                    low = min(float(a.min()) for a in values); high = max(float(a.max()) for a in values)
                    pad = .05 * (high - low or 1)
                    fig.update_yaxes(range=[low-pad, high+pad], title_text="EOG amplitude (raw units)", row=row, col=1)
        fig.update_xaxes(title_text="Time from event onset (s)", rangeslider={"visible": True}, row=len(channels), col=1)
        kind = "no model label" if direction == "UNCLASSIFIED" else labels_are
        fig.update_layout(title=f"{direction} ({kind}) — {selection} — {len(selected)} events",
                          height=680 if len(channels) == 1 else 780, template="plotly_white", dragmode="zoom")
        return fig

    app = Dash(__name__)
    app.layout = html.Div([
        html.H2("EOG viewer — model predictions"),
        html.Label("Sample"),
        dcc.Dropdown(id="sample", value=None, placeholder="Choose a sample or compiled",
                     options=[{"label": s, "value": s} for s in subjects] + [{"label": "Compiled", "value": "compiled"}]),
        dcc.Tabs(id="direction", value=directions[0] if directions else None,
                 children=[dcc.Tab(label="RETURN (unclassified)" if d == "UNCLASSIFIED" else d, value=d) for d in directions]),
        dcc.RadioItems(id="view", value="relevant", inline=True,
                       options=[{"label": "Relevant channel only", "value": "relevant"}, {"label": "Both channels", "value": "both"}]),
        dcc.Graph(id="plot", figure=_empty("Select a sample above to plot"), config={"scrollZoom": True}),
    ])
    app.callback(Output("plot", "figure"), Input("sample", "value"), Input("direction", "value"), Input("view", "value"))(update_figure)
    return app


def launch_viewer(events, labels_are="ML-predicted", port=8050, open_browser=True):
    app = build_app(events, labels_are)
    url = f"http://127.0.0.1:{port}"
    print(f"[viewer] {len(events)} events -> {url}")
    if open_browser:
        threading.Timer(1.5, webbrowser.open, args=[url]).start()
    app.run(debug=False, host="127.0.0.1", port=port)
