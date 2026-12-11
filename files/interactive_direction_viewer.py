"""Browser-based interactive viewer for target-labelled raw EOG waveforms.

Run from the project root or this directory with:
    python files/interactive_direction_viewer.py

The event labels are prepared by ``plot_direction_signals.build_events`` for
offline visualization. This viewer is not the EOG-only inference application.
"""
import threading
import webbrowser

import numpy as np
from dash import Dash, Input, Output, dcc, html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import plot_direction_signals as pds


DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
VERTICAL_DIRS = {"UP", "DOWN"}
SUBJECTS = tuple(pds.SUBJECTS)
PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")
LINE_WIDTH = 1.8
LINE_OPACITY = 0.9
ONSET_FRAC = 0.20
SIGN_VERIFIED = bool(getattr(pds, "SIGN_CONVENTION_VERIFIED", False))
URL = "http://127.0.0.1:8050"
Y_LABEL = "EOG potential difference (dataset units)"


def load_events():
    """Build events with the existing pipeline and normalize their arrays."""
    result = pds.build_events()
    events = result[0] if isinstance(result, tuple) else result
    required = {"subject", "direction", "h", "v", "fs"}
    normalized = []
    for index, event in enumerate(events):
        missing = required - event.keys()
        if missing:
            raise KeyError(
                f"build_events() event {index} lacks {sorted(missing)}; "
                f"available keys: {sorted(event)}"
            )
        horizontal = np.asarray(event["h"], dtype=float).reshape(-1)
        vertical = np.asarray(event["v"], dtype=float).reshape(-1)
        if horizontal.size != vertical.size:
            raise ValueError(f"Event {index} has mismatched horizontal/vertical lengths")
        if not np.isfinite(float(event["fs"])) or float(event["fs"]) <= 0:
            raise ValueError(f"Event {index} has invalid sampling frequency {event['fs']!r}")
        normalized.append({
            "subject": int(event["subject"]),
            "direction": str(event["direction"]).upper(),
            "idx": event.get("event_idx", index),
            "fs": float(event["fs"]),
            "h": horizontal,
            "v": vertical,
        })
    return normalized


EVENTS = load_events()
print(f"Loaded {len(EVENTS)} valid raw-EOG events.")


def scope(selection):
    """Return all events or events from the selected subject."""
    if selection == "compiled":
        return EVENTS
    return [event for event in EVENTS if event["subject"] == int(selection)]


def empty_figure(message):
    """Show an instruction or no-events message without plotting waveforms."""
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 18, "color": "#666"},
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(height=500, template="plotly_white")
    return figure


def onset_index(signal, fraction=ONSET_FRAC):
    """First sample where smoothed absolute slope reaches a fraction of peak."""
    if len(signal) < 5:
        return None
    smoothed = np.convolve(signal, np.ones(3) / 3, mode="same")
    velocity = np.abs(np.diff(smoothed))
    peak = float(velocity.max())
    if peak <= 0:
        return None
    crossings = np.flatnonzero(velocity >= fraction * peak)
    return int(crossings[0]) if crossings.size else None


def net_sign(signal):
    delta = signal - signal[0]
    excursion = delta[int(np.argmax(np.abs(delta)))]
    return int(np.sign(excursion))


def _subject_trace(events, subject, channel):
    """Combine a subject's waveforms into one WebGL trace with hover metadata."""
    x_values, y_values, customdata = [], [], []
    subject_events = [event for event in events if event["subject"] == subject]
    for event in subject_events:
        time = np.arange(event[channel].size, dtype=float) / event["fs"]
        x_values.extend(time.tolist())
        y_values.extend(event[channel].tolist())
        customdata.extend([str(event["idx"])] * time.size)
        x_values.append(None)
        y_values.append(None)
        customdata.append(None)
    return x_values, y_values, customdata, len(subject_events)


def make_figure(selection, direction, view="relevant", markers=("median",)):
    if selection is None:
        return empty_figure("Select S1–S6 or Compiled above to plot")

    pool = scope(selection)
    selected = [event for event in pool if event["direction"] == direction]
    scope_name = "All subjects (compiled)" if selection == "compiled" else f"Subject S{selection}"
    if not selected:
        return empty_figure(f"No valid {direction} events for {scope_name}")

    channels = (["v"] if direction in VERTICAL_DIRS else ["h"])
    if view == "both":
        channels = ["h", "v"]
    channel_names = {"h": "Horizontal EOG (raw)", "v": "Vertical EOG (raw)"}
    figure = make_subplots(
        rows=len(channels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[channel_names[channel] for channel in channels],
    )

    for subject in SUBJECTS:
        subject_events = [event for event in selected if event["subject"] == subject]
        if not subject_events:
            continue
        color = PALETTE[(subject - 1) % len(PALETTE)]
        count = len(subject_events)
        for row, channel in enumerate(channels, start=1):
            x, y, customdata, _ = _subject_trace(subject_events, subject, channel)
            figure.add_trace(go.Scattergl(
                x=x,
                y=y,
                customdata=customdata,
                mode="lines",
                connectgaps=False,
                line={"color": color, "width": LINE_WIDTH},
                opacity=LINE_OPACITY,
                legendgroup=f"S{subject}",
                name=f"S{subject} (n={count})",
                showlegend=(row == 1),
                hovertemplate=(
                    f"S{subject} event %{{customdata}}<br>"
                    f"t=%{{x:.3f}} s<br>{Y_LABEL}=%{{y:.4g}}<extra></extra>"
                ),
            ), row=row, col=1)

    onset_times = []
    onset_points = []
    for event in selected:
        for row, channel in enumerate(channels, start=1):
            index = onset_index(event[channel])
            if index is None:
                continue
            time = index / event["fs"]
            onset_times.append((row, time))
            onset_points.append((row, time, float(event[channel][index]), event["subject"]))

    for row, _channel in enumerate(channels, start=1):
        times = [time for onset_row, time in onset_times if onset_row == row]
        if not times:
            continue
        q1, median, q3 = np.percentile(times, [25, 50, 75])
        if "median" in (markers or []):
            figure.add_vrect(x0=q1, x1=q3, fillcolor="#888", opacity=0.18,
                             line_width=0, layer="below", row=row, col=1)
            figure.add_vline(x=median, line={"color": "black", "width": 2.5, "dash": "dash"},
                             annotation_text=f"median onset {median:.3f} s",
                             annotation_position="top right", row=row, col=1)
        if "events" in (markers or []):
            points = [point for point in onset_points if point[0] == row]
            figure.add_trace(go.Scattergl(
                x=[point[1] for point in points], y=[point[2] for point in points],
                mode="markers", showlegend=False,
                marker={"symbol": "diamond", "size": 7,
                        "color": [PALETTE[(point[3] - 1) % len(PALETTE)] for point in points]},
                hovertemplate="onset t=%{x:.3f} s<extra></extra>"), row=row, col=1)

    signs = [net_sign(event[channels[0]]) for event in selected]
    figure.add_annotation(
        text=f"{channels[0]} net deflection: +{signs.count(1)}, −{signs.count(-1)} of {len(selected)} events",
        xref="paper", yref="paper", x=0, y=1.06, showarrow=False, xanchor="left")

    # Keep amplitude scales fixed across direction tabs for fair comparison.
    for row, channel in enumerate(channels, start=1):
        arrays = [event[channel] for event in pool if event[channel].size]
        if arrays:
            low = min(float(values.min()) for values in arrays)
            high = max(float(values.max()) for values in arrays)
            padding = 0.03 * (high - low or 1.0)
            figure.update_yaxes(range=[low - padding, high + padding], row=row, col=1)

    figure.update_xaxes(
        title_text="Time from event onset (s)",
        row=len(channels),
        col=1,
        rangeslider={"visible": True, "thickness": 0.07},
    )
    figure.update_yaxes(title_text=Y_LABEL)
    figure.update_layout(
        title=f"{direction} — {scope_name} — {len(selected)} events (raw EOG)",
        height=780,
        template="plotly_white",
        dragmode="zoom",
        legend={"title": "Subject (click to hide/show)", "orientation": "h", "y": 1.08},
        margin={"l": 70, "r": 30, "t": 110, "b": 40},
    )
    return figure


app = Dash(__name__)
app.title = "EOG direction viewer"
app.layout = html.Div(style={"fontFamily": "sans-serif", "padding": "12px 24px"}, children=[
    html.H2("EOG direction viewer (raw signals)"),
    html.Div(
        "Direction labels use an unverified target-angle sign convention; "
        "UP/DOWN/LEFT/RIGHT may be mirrored.",
        style={"color": "#c00", "marginBottom": "8px",
               "display": "none" if SIGN_VERIFIED else "block"},
    ),
    html.Div(
        "Offline target-matched visualization. It uses the existing event-building pipeline; "
        "it does not show classifier inference predictions. EOG values are not converted.",
        style={"color": "#555", "marginBottom": "12px"},
    ),
    html.Label("Select one:"),
    dcc.Dropdown(
        id="subject",
        placeholder="Choose S1–S6 or Compiled…",
        clearable=True,
        style={"width": "320px", "marginBottom": "10px"},
        options=[{"label": f"S{subject}", "value": str(subject)} for subject in SUBJECTS]
                + [{"label": "Compiled (all subjects)", "value": "compiled"}],
        value=None,
    ),
    dcc.Tabs(
        id="direction",
        value=DIRECTIONS[0],
        children=[dcc.Tab(label=direction, value=direction) for direction in DIRECTIONS],
    ),
    dcc.RadioItems(
        id="view",
        value="relevant",
        inline=True,
        labelStyle={"marginRight": "18px"},
        style={"margin": "8px 0"},
        options=[
            {"label": " Relevant channel only", "value": "relevant"},
            {"label": " Both channels", "value": "both"},
        ],
    ),
    dcc.Checklist(id="markers", value=["median"], inline=True,
                  options=[{"label": " Median onset + spread band", "value": "median"},
                           {"label": " Per-event onset markers", "value": "events"}]),
    dcc.Graph(
        id="graph",
        figure=empty_figure("Select S1–S6 or Compiled above to plot"),
        config={"scrollZoom": True, "displaylogo": False,
                "toImageButtonOptions": {"scale": 3}},
    ),
])


@app.callback(
    Output("graph", "figure"),
    Input("subject", "value"),
    Input("direction", "value"),
    Input("view", "value"),
    Input("markers", "value"),
)
def update_figure(subject, direction, view, markers):
    return make_figure(subject, direction, view, markers or [])


if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open(URL)).start()
    app.run(debug=False, host="127.0.0.1", port=8050)
