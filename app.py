#!/usr/bin/env python
# coding: utf-8

# In[40]:


import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import ALL, MATCH, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

BASE = Path(__file__).parent if "__file__" in globals() else Path.cwd()

DATA_COLUMNS = ["Date", "Region", "AI_Platform", "AI_Model_Version", "Response_Accuracy", "Correction_Needed",
                "Language", "Device_Type", "Query_Type", "Topic_Category", "User_Rating",
                "User_Experience_Score", "Response_Speed_sec", "Response_Time_Category",
                "Session_Duration_sec", "Input_Text_Length", "Response_Tokens",
                "User_ID", "User_Return_Frequency", "Customer_Support_Interactions",
                "New_Users", "Churned_Users", "Active_Users"]
DATA_FILE = BASE / "deepseek_vs_chatgpt.csv"
if not DATA_FILE.exists():
    DATA_FILE = BASE / "deepseek_vs_chatgpt(3).csv"
df = pd.read_csv(DATA_FILE, usecols=DATA_COLUMNS, parse_dates=["Date"])

iso = pd.read_csv(BASE / "region_iso3.csv")
df = df.merge(iso, on="Region", how="left")

df["Month"] = df["Date"].dt.to_period("M").astype(str)
df["Accuracy_Pct"] = df["Response_Accuracy"] * 100
df["Correction_Pct"] = df["Correction_Needed"] * 100
df["Language"] = df["Language"].map(
    {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "zh": "Chinese"}
).fillna(df["Language"])

MONTHS = sorted(df["Month"].unique())
MONTH_BY_LABEL = {pd.Period(m).strftime("%b %Y"): m for m in MONTHS}
PLATFORMS = ["ChatGPT", "DeepSeek"]

COLORS = {"ChatGPT": "#38bdf8", "DeepSeek": "#a78bfa"}
INK = "#f1f5f9"
MUTED = "#94a3b8"
BG = "#070913"
LINE = "#222c4f"
NIGHT = "#0c1021"
ELEVATED = "#18203c"
ICE = "#7dd3fc"
PERIWINKLE = "#818cf8"
LAVENDER = "#c4b5fd"
AMBER = "#f472b6"
GRID = "#1b2340"
FONT = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"

METRICS = {
    "User_Rating": dict(label="User Rating", suffix=" / 5", fmt=".2f", better="high"),
    "Accuracy_Pct": dict(label="Response Accuracy", suffix="%", fmt=".1f", better="high"),
    "Response_Speed_sec": dict(label="Response Speed", suffix=" sec", fmt=".2f", better="low"),
    "Correction_Pct": dict(label="Correction Rate", suffix="%", fmt=".1f", better="low"),
    "Session_Duration_sec": dict(label="Session Length", suffix=" sec", fmt=".1f", better="high"),
}
SEGMENTS = {
    "Language": "Language",
    "Device_Type": "Device",
    "Query_Type": "Query Type",
    "Topic_Category": "Topic",
}


def _build_iso_centroids():
    try:
        import plotly
        pkg = Path(plotly.__file__).parent
        for candidate in pkg.rglob("countries*.json"):
            data = json.loads(candidate.read_text(encoding="utf-8"))
            out = {}
            for feat in data.get("features", []):
                code = feat.get("id") or feat.get("properties", {}).get("ISO_A3")
                geom = feat.get("geometry") or {}
                coords = geom.get("coordinates") or []
                pts = []
                def _walk(c):
                    if not c:
                        return
                    if isinstance(c[0], (int, float)) and len(c) >= 2:
                        pts.append((float(c[0]), float(c[1])))
                    else:
                        for sub in c:
                            _walk(sub)
                _walk(coords)
                if code and pts:
                    lons = [p[0] for p in pts]
                    lats = [p[1] for p in pts]
                    out[code] = (sum(lons) / len(lons), sum(lats) / len(lats))
            if out:
                return out
    except Exception:
        pass
    return {}


ISO_CENTROIDS = _build_iso_centroids()
ISO_CENTROIDS.update({
    "KOR": (127.8, 36.5), "PRK": (127.1, 40.3), "COG": (15.8, -0.2), "COD": (21.8, -4.0),
    "NIU": (-169.9, -19.0), "TZA": (34.9, -6.4), "SGS": (-36.6, -54.4), "LTU": (23.9, 55.2),
    "KAZ": (66.9, 48.0), "FJI": (178.0, -17.7),
})


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i: i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def axis_title(m):
    unit = m["suffix"].replace(" / 5", "").strip()
    return f'{m["label"]} ({unit})' if unit else m["label"]


def month_label(m):
    return pd.Period(m).strftime("%b %Y")


def style(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        autosize=True,
        height=height,
        margin=dict(l=52, r=18, t=42, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=INK),
        legend=dict(
            orientation="h",
            y=1.035,
            yanchor="bottom",
            x=0,
            xanchor="left",
            title=None,
            traceorder="normal",
            bgcolor="rgba(12, 16, 33, 0.78)",
            bordercolor=LINE,
            borderwidth=1,
            font=dict(size=11, color=INK),
            itemsizing="constant",
            itemclick="toggle",
            itemdoubleclick=False,
        ),
        clickmode="event",
        hovermode="closest",
        transition_duration=0,
        hoverlabel=dict(font_size=12, bgcolor=ELEVATED, bordercolor=PERIWINKLE, font_color=INK),
    )
    axis = dict(
        zerolinecolor=GRID,
        linecolor=LINE,
        tickfont=dict(color=MUTED, size=11.5),
        automargin=True,
        title_font=dict(size=12, color=MUTED),
        ticks="",
    )
    fig.update_xaxes(gridcolor=GRID, showgrid=False, **axis)
    fig.update_yaxes(gridcolor=GRID, **axis)
    return fig


def empty_fig(message="No sessions match this view. Press Reset Filters.", height=360):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=MUTED))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, height)


def fig_trend(frame, metric, selected_month, active_platform=None):
    if frame.empty:
        return empty_fig(height=330)
    m = METRICS[metric]
    grp = frame.groupby(["Month", "AI_Platform"])[metric]
    d = grp.agg(mean="mean", n="count").reset_index().dropna(subset=["mean"])
    if d.empty:
        return empty_fig("No valid observations for this measure.", height=330)
    d["month_str"] = d["Month"].map(month_label)
    fig = px.line(
        d, x="Month", y="mean", color="AI_Platform", markers=True,
        custom_data=["month_str", "n"],
        color_discrete_map=COLORS,
        category_orders={"AI_Platform": PLATFORMS, "Month": MONTHS},
    )
    for tr in fig.data:
        p_name = tr.name
        is_active = (not active_platform) or (p_name == active_platform)
        base_size = 8.5 if (active_platform and is_active) else 7.0
        sizes = [12 if (selected_month and x == selected_month) else base_size for x in tr.x]
        line_w = [2.5 if (selected_month and x == selected_month) else (1.5 if (active_platform and is_active) else 0) for x in tr.x]
        tr.update(
            opacity=1.0 if is_active else 0.22,
            marker=dict(
                size=sizes,
                color=COLORS.get(p_name, PERIWINKLE),
                line=dict(color=INK, width=line_w),
            ),
            line=dict(
                width=3.6 if (active_platform and is_active) else (2.5 if is_active else 1.5),
                dash="solid" if is_active else "dot",
            ),
            hovertemplate=(
                f"%{{y:{m['fmt']}}}{m['suffix']} (n=%{{customdata[1]:,}})"
                f"<extra>%{{fullData.name}}</extra>"
            ),
        )
    fig.update_xaxes(title=None, tickangle=0, type="category", tickmode="array",
                     tickvals=MONTHS[::3], ticktext=[month_label(x) for x in MONTHS[::3]],
                     showspikes=True, spikecolor=PERIWINKLE, spikethickness=1, spikedash="dot")
    fig.update_yaxes(title=axis_title(m))
    if selected_month:
        fig.add_shape(type="line", x0=selected_month, x1=selected_month, y0=0, y1=1,
                      yref="paper", line=dict(color=LAVENDER, width=1.5, dash="dot"))
    style(fig, 330)
    fig.update_layout(clickmode="event", hovermode="x unified")
    return fig


def fig_segment(frame, metric, seg_col, selected_val, active_platform=None):
    if frame.empty:
        return empty_fig(height=160)
    m = METRICS[metric]
    grp = frame.groupby([seg_col, "AI_Platform"])[metric]
    d = grp.agg(mean="mean", n="count").reset_index().dropna(subset=["mean"])
    if d.empty:
        return empty_fig("No valid observations for this measure.", height=160)

    if metric == "Correction_Pct":
        order_asc = d.groupby(seg_col)["mean"].mean().sort_values(ascending=True).index.tolist()
        fig = go.Figure()
        for p in PLATFORMS:
            sub = d[d["AI_Platform"] == p].copy()
            if sub.empty:
                continue
            sub[seg_col] = pd.Categorical(sub[seg_col], categories=order_asc, ordered=True)
            sub = sub.sort_values(seg_col)
            p_dim = bool(active_platform and p != active_platform)
            opacities = [0.18 if p_dim else (1.0 if (not selected_val or v == selected_val) else 0.28) for v in sub[seg_col]]
            labels_txt = [
                f"{c:.1f}% (n={int(n):,}{' · Low n' if n < 30 else ''})"
                for c, n in zip(sub["mean"], sub["n"])
            ]
            flags = [" · Low n" if n < 30 else "" for n in sub["n"]]
            fig.add_bar(
                y=sub[seg_col].astype(str).tolist(),
                x=sub["mean"].tolist(),
                orientation="h",
                name=p,
                marker=dict(
                    color=COLORS[p],
                    opacity=opacities,
                    line=dict(color=INK, width=1.4 if (active_platform == p) else 0),
                ),
                customdata=list(zip(sub["n"], flags, sub[seg_col].astype(str).tolist())),
                text=labels_txt,
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Correction Rate: %{x:.1f}% (n=%{customdata[0]:,}%{customdata[1]})"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        for p in PLATFORMS:
            p_sub = frame[frame["AI_Platform"] == p]["Correction_Pct"].dropna()
            if not p_sub.empty:
                fig.add_vline(
                    x=float(p_sub.mean()), line_dash="dot", line_width=1.4,
                    line_color=rgba(COLORS[p], 0.2 if (active_platform and p != active_platform) else 0.65),
                )
        xmax = float(d["mean"].max()) if not d.empty else 20.0
        style(fig, 160)
        fig.update_layout(barmode="group", bargap=0.32, clickmode="event", margin=dict(l=15, r=105, t=30, b=24))
        fig.update_yaxes(title=None, automargin=True, categoryorder="array", categoryarray=order_asc)
        fig.update_xaxes(title="Correction Rate (%)", ticksuffix="%",
                         range=[0, max(xmax * 1.34, 22)], showgrid=True)
        return fig

    order = d.groupby(seg_col)["mean"].mean().sort_values(ascending=False).index.tolist()
    fig = px.bar(
        d, x=seg_col, y="mean", color="AI_Platform", barmode="group",
        custom_data=["n", seg_col],
        color_discrete_map=COLORS,
        category_orders={"AI_Platform": PLATFORMS, seg_col: order},
    )
    bar_suffix = "%" if m["suffix"] == "%" else ""
    fig.update_traces(
        texttemplate=f"%{{y:{m['fmt']}}}{bar_suffix}", textposition="outside", cliponaxis=False,
        hovertemplate=(
            f"<b>%{{x}}</b><br>"
            f"%{{y:{m['fmt']}}}{m['suffix']} (n=%{{customdata[0]:,}})"
            f"<extra>%{{fullData.name}}</extra>"
        ),
    )
    for tr in fig.data:
        p_dim = bool(active_platform and tr.name != active_platform)
        tr.marker.opacity = [0.18 if p_dim else (1.0 if (not selected_val or x == selected_val) else 0.28) for x in tr.x]
        if active_platform and tr.name == active_platform:
            tr.marker.line = dict(color=INK, width=1.4)
    fig.update_xaxes(title=None, tickangle=-22 if seg_col == "Topic_Category" else 0)
    ymax = d["mean"].max()
    fig.update_yaxes(title=axis_title(m),
                     range=[0, float(ymax) * 1.28] if pd.notna(ymax) and ymax > 0 else None)
    style(fig, 160)
    fig.update_layout(clickmode="event", margin=dict(l=50, r=14, t=30, b=26))
    return fig


def fig_radar(frame, benchmark_frame=None):
    if frame.empty:
        return empty_fig("No sessions match this view.", 400)
    active_platforms = [p for p in PLATFORMS if p in frame["AI_Platform"].unique()]
    single_mode = len(active_platforms) == 1
    if single_mode and benchmark_frame is not None and not benchmark_frame.empty:
        other = [p for p in PLATFORMS if p != active_platforms[0] and p in benchmark_frame["AI_Platform"].unique()]
    else:
        other = []
    if not single_mode and len(active_platforms) < 2:
        return empty_fig("The radar needs sessions from at least one platform.", 400)

    def _agg(src):
        return src.groupby("AI_Platform").agg(
            acc=("Accuracy_Pct", "mean"), acc_n=("Accuracy_Pct", "count"),
            rating=("User_Rating", "mean"), rating_n=("User_Rating", "count"),
            speed=("Response_Speed_sec", "mean"), speed_n=("Response_Speed_sec", "count"),
            corr=("Correction_Pct", "mean"), corr_n=("Correction_Pct", "count"),
            sess=("Session_Duration_sec", "mean"), sess_n=("Session_Duration_sec", "count"),
        )

    g_active = _agg(frame)
    g_bench = _agg(benchmark_frame) if other else None
    axes = ["Accuracy", "User Rating", "Speed", "Fewer Corrections", "Session Length"]
    fig = go.Figure()
    all_speeds = pd.concat([g_active["speed"]] + ([g_bench.loc[other, "speed"]] if g_bench is not None else []))
    all_sess = pd.concat([g_active["sess"]] + ([g_bench.loc[other, "sess"]] if g_bench is not None else []))
    min_speed = all_speeds.min()
    max_sess = all_sess.max()

    def _add_trace(r, p, is_ref=False):
        acc, rating, speed, corr_pct, sess = r["acc"], r["rating"], r["speed"], r["corr"], r["sess"]
        scores = [
            acc if pd.notna(acc) else np.nan,
            rating / 5 * 100 if pd.notna(rating) else np.nan,
            (min_speed / speed * 100) if pd.notna(speed) and speed > 0 else np.nan,
            (100 - corr_pct) if pd.notna(corr_pct) else np.nan,
            (sess / max_sess * 100) if pd.notna(sess) and max_sess > 0 else np.nan,
        ]
        raw = [
            f"{acc:.1f}% (n={int(r['acc_n']):,})" if pd.notna(acc) else "Unavailable",
            f"{rating:.2f} / 5 (n={int(r['rating_n']):,})" if pd.notna(rating) else "Unavailable",
            f"{speed:.2f} sec (n={int(r['speed_n']):,})" if pd.notna(speed) else "Unavailable",
            f"{corr_pct:.1f}% Corrected (n={int(r['corr_n']):,})" if pd.notna(corr_pct) else "Unavailable",
            f"{sess:.1f} sec/session (n={int(r['sess_n']):,})" if pd.notna(sess) else "Unavailable",
        ]
        label = f"{p} (Benchmark)" if is_ref else p
        cd_rows = [[p, txt] for txt in (raw + raw[:1])]
        fig.add_trace(go.Scatterpolar(
            r=scores + scores[:1], theta=axes + axes[:1], name=label,
            fill="none" if is_ref else ("toself" if np.isfinite(scores).all() else "none"),
            connectgaps=False,
            fillcolor=rgba(COLORS[p], 0.28 if single_mode else 0.18),
            line=dict(color=rgba(COLORS[p], 0.35) if is_ref else COLORS[p],
                      width=1.6 if is_ref else (3.2 if single_mode else 2.5),
                      dash="dot" if is_ref else "solid"),
            marker=dict(
                size=8 if is_ref else 13,
                color=rgba(COLORS[p], 0.45) if is_ref else COLORS[p],
                line=dict(color=INK, width=1.5 if not is_ref else 0),
            ),
            mode="lines+markers",
            hoveron="points",
            customdata=cd_rows,
            hovertemplate="%{theta}: %{customdata[1]}<extra>%{fullData.name}</extra>",
        ))

    for p in PLATFORMS:
        if p in g_active.index:
            _add_trace(g_active.loc[p], p, is_ref=False)
        elif p in other and g_bench is not None and p in g_bench.index:
            _add_trace(g_bench.loc[p], p, is_ref=True)
    fig.update_layout(polar=dict(
        bgcolor="rgba(12,16,33,0.55)",
        radialaxis=dict(range=[0, 100], ticksuffix="%", tickvals=[25, 50, 75, 100],
                        gridcolor="#2b3863", tickfont=dict(size=11, color=MUTED),
                        linecolor="#2b3863", showline=False, angle=90),
        angularaxis=dict(gridcolor="#2b3863", linecolor="#2b3863",
                         tickfont=dict(size=12, color=INK), rotation=90, direction="clockwise", showticklabels=True),
    ))
    style(fig, 400)
    fig.update_layout(margin=dict(l=72, r=72, t=62, b=45), clickmode="event",
                      legend=dict(x=0.5, xanchor="center", y=1.12, yanchor="bottom", font=dict(color=INK, size=12)))
    return fig


def fig_gap(frame, metric, selected_cell=None):
    m = METRICS[metric]
    if frame.empty:
        return empty_fig("No sessions match this view.", 400)
    n_platforms = frame["AI_Platform"].nunique()
    if n_platforms == 1:
        p = frame["AI_Platform"].iloc[0]
        groups = frame.groupby(["Language", "Device_Type"])[metric]
        vals = groups.mean().unstack("Device_Type")
        cnts = groups.count().unstack("Device_Type").reindex_like(vals)
        if vals.dropna(how="all").empty:
            return empty_fig("No valid observations for this measure.", 400)
        unit_lbl = m["suffix"].strip()
        text = vals.map(lambda v: "" if pd.isna(v) else f"{v:{m['fmt']}}")
        cscale = [[0, "#141a33"], [1, COLORS[p]]] if m["better"] == "high" else [[0, COLORS[p]], [1, "#141a33"]]
        fig = go.Figure(go.Heatmap(
            z=vals.values, x=vals.columns.tolist(), y=vals.index.tolist(),
            colorscale=cscale, hoverongaps=False,
            text=text.values, texttemplate="%{text}", textfont=dict(size=13, color=INK),
            customdata=cnts.values,
            hovertemplate=("<b>%{y} on %{x}</b><br>" + p + ": %{z:" + m["fmt"] + "}" + m["suffix"] +
                           " (n=%{customdata:,.0f})<extra></extra>"),
            colorbar=dict(title=dict(text=unit_lbl or "Value", side="top", font=dict(color=MUTED, size=12)),
                          thickness=9, len=0.85, tickfont=dict(size=11, color=MUTED), outlinewidth=0),
            xgap=2, ygap=2,
        ))
        if selected_cell and len(selected_cell) == 2:
            sel_lang, sel_dev = selected_cell
            if sel_lang in vals.index and sel_dev in vals.columns:
                xi = list(vals.columns).index(sel_dev)
                yi = list(vals.index).index(sel_lang)
                fig.add_shape(type="rect", x0=xi - 0.5, x1=xi + 0.5, y0=yi - 0.5, y1=yi + 0.5,
                              line=dict(color=INK, width=2.5), fillcolor="rgba(0,0,0,0)")
        fig.update_xaxes(title=None)
        fig.update_yaxes(title=None, autorange="reversed")
        style(fig, 400)
        fig.update_layout(clickmode="event", margin=dict(l=72, r=30, t=25, b=45))
        return fig
    groups = frame.groupby(["Language", "Device_Type", "AI_Platform"])[metric]
    d = groups.mean().unstack("AI_Platform")
    n = groups.count().unstack("AI_Platform")
    d = d.dropna(subset=PLATFORMS)
    if d.empty:
        return empty_fig("No language and device pair has both platforms in this view.", 400)
    gap = (d["DeepSeek"] - d["ChatGPT"]).unstack("Device_Type")
    cg = d["ChatGPT"].unstack("Device_Type").reindex_like(gap)
    ds = d["DeepSeek"].unstack("Device_Type").reindex_like(gap)
    cg_n = n["ChatGPT"].unstack("Device_Type").reindex_like(gap)
    ds_n = n["DeepSeek"].unstack("Device_Type").reindex_like(gap)
    unit = " pp" if m["suffix"] == "%" else " s" if m["suffix"] == " sec" else " pts"
    limit = max(np.nanmax(np.abs(gap.values)), 1e-9)
    text = gap.map(lambda v: "" if pd.isna(v) else f"{v:+{m['fmt']}}")
    fig = go.Figure(go.Heatmap(
        z=gap.values, x=gap.columns.tolist(), y=gap.index.tolist(),
        zmin=-limit, zmax=limit, zmid=0,
        colorscale=([[0, "#38bdf8"], [0.5, "#18203c"], [1, "#a78bfa"]] if m["better"] == "high"
                    else [[0, "#a78bfa"], [0.5, "#18203c"], [1, "#38bdf8"]]),
        hoverongaps=False,
        text=text.values, texttemplate="%{text}", textfont=dict(size=13, color=INK),
        customdata=np.dstack([cg.values, ds.values, cg_n.values, ds_n.values]),
        hovertemplate=("<b>%{y} on %{x}</b><br>ChatGPT: %{customdata[0]:" + m["fmt"] + "}"
                       " (n=%{customdata[2]:,.0f})<br>DeepSeek: %{customdata[1]:" + m["fmt"] + "}"
                       " (n=%{customdata[3]:,.0f})<br>Gap: %{z:+" + m["fmt"] + "}" + unit + "<extra></extra>"),
        colorbar=dict(title=dict(text="Δ (" + unit.strip() + ")", side="top", font=dict(color=MUTED, size=12)),
                      thickness=9, len=0.85, tickfont=dict(size=11, color=MUTED), outlinewidth=0),
        xgap=2, ygap=2,
    ))
    if selected_cell and len(selected_cell) == 2:
        sel_lang, sel_dev = selected_cell
        if sel_lang in gap.index and sel_dev in gap.columns:
            xi = list(gap.columns).index(sel_dev)
            yi = list(gap.index).index(sel_lang)
            fig.add_shape(type="rect", x0=xi - 0.5, x1=xi + 0.5, y0=yi - 0.5, y1=yi + 0.5,
                          line=dict(color=INK, width=2.5), fillcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None, autorange="reversed")
    style(fig, 400)
    fig.update_layout(clickmode="event", margin=dict(l=72, r=30, t=25, b=45))
    return fig


def fig_sankey(frame, selected_filters=None, pct_mode=False):
    if frame.empty:
        return empty_fig(height=370)
    d = frame[["AI_Platform", "Topic_Category", "User_Rating", "Correction_Needed"]].copy()
    d["Rating"] = d["User_Rating"].astype(int).astype(str) + " Stars"
    d["Outcome"] = np.where(d["Correction_Needed"] == 1, "Needed a Correction", "No Correction Recorded")
    levels = ["AI_Platform", "Topic_Category", "Rating", "Outcome"]

    topic_owner = d.groupby("Topic_Category")["AI_Platform"].agg(lambda s: s.mode().iat[0])

    sel_map = dict(selected_filters or ())
    sel_node_keys = set()
    if "AI_Platform" in sel_map:
        sel_node_keys.add(("AI_Platform", sel_map["AI_Platform"]))
    if "Topic_Category" in sel_map:
        sel_node_keys.add(("Topic_Category", sel_map["Topic_Category"]))
    if "User_Rating" in sel_map:
        sel_node_keys.add(("Rating", f"{int(sel_map['User_Rating'])} Stars"))
    if "Correction_Needed" in sel_map:
        sel_node_keys.add(("Outcome", "Needed a Correction" if sel_map["Correction_Needed"] == 1 else "No Correction Recorded"))

    col_x = {"AI_Platform": 0.01, "Topic_Category": 0.34, "Rating": 0.67, "Outcome": 0.99}
    labels, index, node_x, node_y = [], {}, [], []
    for lvl in levels:
        vals = sorted(d[lvl].unique())
        if lvl == "AI_Platform":
            vals = [p for p in PLATFORMS if p in vals]
        elif lvl == "Topic_Category":
            vals = sorted(vals, key=lambda v: (0 if topic_owner[v] == "ChatGPT" else 1, v))
        count = len(vals)
        for idx_v, v in enumerate(vals):
            index[(lvl, v)] = len(labels)
            labels.append(v)
            node_x.append(col_x[lvl])
            node_y.append((idx_v + 0.5) / max(count, 1))

    node_colors = [None] * len(labels)
    node_line_colors = ["rgba(0,0,0,0)"] * len(labels)
    node_line_widths = [0] * len(labels)
    for (lvl, v), i in index.items():
        if lvl == "AI_Platform":
            base = COLORS[v]
            alpha = 1.0
        elif lvl == "Topic_Category":
            base = COLORS[topic_owner[v]]
            alpha = 0.85
        elif lvl == "Rating":
            base = PERIWINKLE
            alpha = 0.9
        else:
            base = AMBER if v == "Needed a Correction" else ICE
            alpha = 0.9
        if sel_node_keys and (lvl, v) in sel_node_keys:
            node_colors[i] = rgba(base, 1.0) if base.startswith("#") else base
            node_line_colors[i] = INK
            node_line_widths[i] = 2
        elif sel_node_keys and any(k[0] == lvl for k in sel_node_keys):
            node_colors[i] = rgba(base, 0.28) if base.startswith("#") else base
        else:
            node_colors[i] = rgba(base, alpha) if base.startswith("#") and alpha < 1.0 else base

    total_n = len(d)
    src, tgt, val, link_colors, link_cd = [], [], [], [], []
    for a, b in zip(levels[:-1], levels[1:]):
        src_totals = d.groupby(a).size().to_dict()
        g = d.groupby([a, b]).size().reset_index(name="n")
        for _, row in g.iterrows():
            n_val = int(row["n"])
            s_tot = src_totals.get(row[a], n_val) or 1
            display_val = round(n_val / total_n * 100, 2) if pct_mode and total_n else n_val
            src.append(index[(a, row[a])])
            tgt.append(index[(b, row[b])])
            val.append(display_val)
            pct_of_src = n_val / s_tot * 100
            pct_of_view = n_val / total_n * 100 if total_n else 0.0
            a_col = "User_Rating" if a == "Rating" else ("Correction_Needed" if a == "Outcome" else a)
            a_val = int(row[a].split()[0]) if a == "Rating" else (int(row[a] == "Needed a Correction") if a == "Outcome" else row[a])
            b_col = "User_Rating" if b == "Rating" else ("Correction_Needed" if b == "Outcome" else b)
            b_val = int(row[b].split()[0]) if b == "Rating" else (int(row[b] == "Needed a Correction") if b == "Outcome" else row[b])
            link_cd.append((n_val, pct_of_src, pct_of_view, a_col, a_val, b_col, b_val))
            sel_levels = {k[0] for k in sel_node_keys}
            link_active = True
            if sel_node_keys:
                if a in sel_levels and (a, row[a]) not in sel_node_keys:
                    link_active = False
                if b in sel_levels and (b, row[b]) not in sel_node_keys:
                    link_active = False
            if a == "AI_Platform":
                link_colors.append(rgba(COLORS[row[a]], 0.45 if link_active else 0.06))
            elif a == "Topic_Category":
                link_colors.append(rgba(COLORS[topic_owner[row[a]]], 0.36 if link_active else 0.06))
            else:
                if row[b] == "Needed a Correction":
                    link_colors.append(rgba(AMBER, 0.48 if link_active else 0.06))
                else:
                    link_colors.append(rgba(ICE, 0.28 if link_active else 0.05))

    node_cd = []
    for lvl, v in index:
        sub = d[d[lvl] == v]
        share = len(sub) / total_n * 100 if total_n else 0.0
        corr_rate = sub["Correction_Needed"].mean() * 100 if len(sub) else 0.0
        detail = f"{share:.1f}% of View" if lvl == "Outcome" else f"{share:.1f}% of View · {corr_rate:.1f}% Corrected"
        if lvl == "Rating":
            node_cd.append(("User_Rating", int(v.split()[0]), detail))
        elif lvl == "Outcome":
            node_cd.append(("Correction_Needed", int(v == "Needed a Correction"), detail))
        else:
            node_cd.append((lvl, v, detail))

    if pct_mode:
        link_hover = ("%{source.label} → %{target.label}<br>"
                      "%{customdata[0]:,} Sessions · %{customdata[1]:.1f}% of %{source.label} · %{customdata[2]:.1f}% of View"
                      "<extra></extra>")
        node_hover = "%{label}<br>%{value:.1f}% of View · %{customdata[2]}<extra></extra>"
    else:
        link_hover = ("%{source.label} → %{target.label}<br>"
                      "%{customdata[0]:,} Sessions · %{customdata[1]:.1f}% of %{source.label} · %{customdata[2]:.1f}% of View"
                      "<extra></extra>")
        node_hover = "%{label}<br>%{value:,} Sessions · %{customdata[2]}<extra></extra>"

    fig = go.Figure(go.Sankey(
        arrangement="perpendicular",
        domain=dict(x=[0.01, 0.99], y=[0.06, 0.86]),
        textfont=dict(color=INK, size=10.5, family=FONT),
        node=dict(label=labels, color=node_colors, pad=4, thickness=8,
                  x=node_x, y=node_y,
                  customdata=node_cd,
                  line=dict(color=node_line_colors, width=node_line_widths),
                  hovertemplate=node_hover),
        link=dict(source=src, target=tgt, value=val, color=link_colors,
                  customdata=link_cd,
                  hovertemplate=link_hover),
    ))
    for title_txt, xpos, xanchor in [("Platform", 0.01, "left"), ("Topic", 0.34, "center"),
                                      ("Rating", 0.67, "center"), ("Outcome", 0.99, "right")]:
        fig.add_annotation(
            x=xpos, y=0.98, xref="paper", yref="paper", text=title_txt,
            showarrow=False, xanchor=xanchor, yanchor="top",
            font=dict(size=11, color=LAVENDER, family=FONT),
        )
    fig.update_layout(
        autosize=False, height=370, margin=dict(l=8, r=8, t=4, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=10.5, color=INK),
        clickmode="event",
    )
    return fig


GLOBE_METRICS = {
    "share": {"label": "Platform Share", "title": "DeepSeek Share of Sessions by Region"},
    "Accuracy_Pct": {"label": "Response Accuracy", "title": "Response Accuracy by Region"},
    "Response_Speed_sec": {"label": "Response Speed", "title": "Response Speed by Region"},
    "Correction_Pct": {"label": "Correction Rate", "title": "Correction Rate by Region"},
}


def fig_map(frame, globe_metric="share", selected_iso=None):
    if frame.empty:
        return empty_fig(height=440)
    globe_metric = globe_metric if globe_metric in GLOBE_METRICS else "share"
    n_platforms = frame["AI_Platform"].nunique()
    counts = frame.groupby(["Region", "ISO3", "AI_Platform"]).size().unstack("AI_Platform", fill_value=0)
    for p in PLATFORMS:
        if p not in counts.columns:
            counts[p] = 0
    g = counts.reset_index()
    g.columns.name = None
    g["Total sessions"] = g["ChatGPT"] + g["DeepSeek"]
    g["DeepSeek share"] = np.where(g["Total sessions"] > 0, g["DeepSeek"] / g["Total sessions"] * 100, np.nan)

    if globe_metric == "share":
        if n_platforms == 1:
            p = frame["AI_Platform"].iloc[0]
            z = g["Total sessions"]
            if p == "ChatGPT":
                cscale = [[0.0, "#0c1e35"], [0.5, "#0284c7"], [1.0, "#7dd3fc"]]
            else:
                cscale = [[0.0, "#1e1638"], [0.5, "#7c3aed"], [1.0, "#c4b5fd"]]
            zmin, zmax, zmid = 0, float(z.max()) if len(z) else 1, None
            cb_title = f"{p} Sessions"
            cb_suffix = ""
            cb_vals = None
            hover = f"<b>%{{customdata[0]}}</b><br>{p}: %{{z:,}} Sessions<extra></extra>"
            cd = list(zip(g["Region"]))
        else:
            z = g["DeepSeek share"]
            cscale = [[0.0, "#38bdf8"], [0.5, "#18203c"], [1.0, "#a78bfa"]]
            zmin, zmax, zmid = 0, 100, 50
            cb_title = "DeepSeek Share"
            cb_suffix = "%"
            cb_vals = [0, 25, 50, 75, 100]
            hover = (
                "<b>%{customdata[0]}</b><br>"
                "Total: %{customdata[1]:,} Sessions<br>"
                "ChatGPT: %{customdata[2]:,} · DeepSeek: %{customdata[3]:,}<br>"
                "DeepSeek Share: %{z:.1f}%<extra></extra>"
            )
            cd = list(zip(g["Region"], g["Total sessions"], g["ChatGPT"], g["DeepSeek"]))
        plot_df = g
    else:
        m = METRICS[globe_metric]
        overall = frame.groupby("ISO3")[globe_metric].agg(val="mean", n="count")
        by_p = frame.groupby(["ISO3", "AI_Platform"])[globe_metric].agg(["mean", "count"]).unstack("AI_Platform")
        plot_df = g.set_index("ISO3").join(overall)
        for p in PLATFORMS:
            if ("mean", p) in by_p.columns:
                plot_df[f"{p}_mean"] = by_p[("mean", p)]
                plot_df[f"{p}_n"] = by_p[("count", p)].fillna(0).astype(int)
            else:
                plot_df[f"{p}_mean"] = np.nan
                plot_df[f"{p}_n"] = 0
        plot_df = plot_df.reset_index().dropna(subset=["val"])
        if plot_df.empty:
            return empty_fig("No valid observations for this measure across regions.", 440)
        z = plot_df["val"]
        if n_platforms == 1 and frame["AI_Platform"].iloc[0] == "ChatGPT":
            cscale = [[0.0, "#0c1e35"], [0.5, "#0284c7"], [1.0, "#7dd3fc"]]
        elif n_platforms == 1 and frame["AI_Platform"].iloc[0] == "DeepSeek":
            cscale = [[0.0, "#1e1638"], [0.5, "#7c3aed"], [1.0, "#c4b5fd"]]
        elif globe_metric == "Accuracy_Pct":
            cscale = [[0, "#18203c"], [0.5, "#60a5fa"], [1, "#7dd3fc"]]
        elif globe_metric == "Response_Speed_sec":
            cscale = [[0, "#38bdf8"], [0.5, "#818cf8"], [1, "#f472b6"]]
        else:
            cscale = [[0, "#18203c"], [0.5, "#818cf8"], [1, "#f472b6"]]
        zmin, zmax, zmid = float(z.min()), float(z.max()), None
        if np.isclose(zmin, zmax):
            zmin, zmax = max(0.0, zmin - 1.0), zmax + 1.0
        cb_title = m["label"]
        cb_suffix = m["suffix"]
        cb_vals = None
        fmt = m["fmt"]
        sfx = m["suffix"]
        cg_txt = [f"{v:{fmt}}{sfx} (n={n:,})" if pd.notna(v) else "No Data" for v, n in zip(plot_df["ChatGPT_mean"], plot_df["ChatGPT_n"])]
        ds_txt = [f"{v:{fmt}}{sfx} (n={n:,})" if pd.notna(v) else "No Data" for v, n in zip(plot_df["DeepSeek_mean"], plot_df["DeepSeek_n"])]
        hover = (
            "<b>%{customdata[0]}</b><br>"
            f"{m['label']}: %{{z:{fmt}}}{sfx} (n=%{{customdata[1]:,}})<br>"
            "ChatGPT: %{customdata[2]}<br>"
            "DeepSeek: %{customdata[3]}<extra></extra>"
        )
        cd = list(zip(plot_df["Region"], plot_df["n"].astype(int), cg_txt, ds_txt))

    locs = plot_df["ISO3"].tolist()
    line_widths = [2.6 if (selected_iso and code == selected_iso) else 0.7 for code in locs]
    line_colors = ["#f1f5f9" if (selected_iso and code == selected_iso) else "#2b3863" for code in locs]

    fig = go.Figure(go.Choropleth(
        locations=locs,
        locationmode="ISO-3",
        z=z.tolist(),
        zmin=zmin, zmax=zmax, zmid=zmid,
        colorscale=cscale,
        customdata=cd,
        hovertemplate=hover,
        marker_line_color=line_colors,
        marker_line_width=line_widths,
        colorbar=dict(
            title=dict(text=cb_title, side="top", font=dict(color=MUTED, size=11)),
            x=0.80, xanchor="left", y=0.50, yanchor="middle",
            thickness=9, len=0.62, tickvals=cb_vals,
            ticksuffix=cb_suffix, tickcolor=MUTED, tickfont=dict(color=MUTED, size=10.5),
            ticklen=4, outlinewidth=0,
        ),
    ))

    geo_cfg = dict(
        domain=dict(x=[0.0, 0.78], y=[0.02, 0.98]),
        projection_type="orthographic",
        showframe=True, framecolor="rgba(129, 140, 248, 0.35)", framewidth=1.4,
        showcoastlines=True, coastlinecolor="#2b3863", coastlinewidth=0.7,
        showcountries=True, countrycolor="#2b3863", countrywidth=0.7,
        showocean=True, oceancolor="#070913",
        showland=True, landcolor="#141a33",
        bgcolor="rgba(0,0,0,0)",
    )

    if selected_iso and selected_iso in ISO_CENTROIDS:
        lon, lat = ISO_CENTROIDS[selected_iso]
        geo_cfg["projection_rotation"] = dict(lon=lon, lat=lat, roll=0)
        geo_cfg["projection_scale"] = 1.65
        fig.add_trace(go.Scattergeo(
            lon=[lon], lat=[lat],
            mode="markers",
            marker=dict(size=10, color="#f472b6", line=dict(color=INK, width=2)),
            hoverinfo="skip",
            showlegend=False,
        ))
        sel_row = plot_df[plot_df["ISO3"] == selected_iso]
        if not sel_row.empty:
            r0 = sel_row.iloc[0]
            reg_lbl = r0["Region"]
            if globe_metric == "share":
                badge_txt = f"<b>{reg_lbl}</b> · {int(r0['Total sessions']):,} sessions ({r0['DeepSeek share']:.1f}% DeepSeek)"
            else:
                m = METRICS[globe_metric]
                badge_txt = f"<b>{reg_lbl}</b> · {m['label']}: {r0['val']:{m['fmt']}}{m['suffix']} (n={int(r0['n']):,})"
            fig.add_annotation(
                x=0.02, y=0.03, xref="paper", yref="paper",
                text=badge_txt, showarrow=False, xanchor="left", yanchor="bottom",
                bgcolor="rgba(24, 32, 60, 0.92)", bordercolor=PERIWINKLE, borderwidth=1, borderpad=6,
                font=dict(size=11.5, color=INK, family=FONT),
            )
    else:
        geo_cfg["projection_rotation"] = dict(lon=20, lat=15, roll=0)
        geo_cfg["projection_scale"] = 1.0

    fig.update_geos(**geo_cfg)
    fig.update_layout(
        autosize=True, height=440, margin=dict(l=6, r=8, t=12, b=12), paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=INK),
        dragmode="pan",
        clickmode="event",
    )
    return fig


def fig_region_counts(frame, selected_iso=None, active_platform=None):
    if frame.empty:
        return empty_fig(height=440)
    counts = frame.groupby(["Region", "ISO3", "AI_Platform"]).size().unstack(fill_value=0).reindex(columns=PLATFORMS, fill_value=0)
    totals = counts.sum(axis=1)
    top = totals.nlargest(8).index.tolist()
    if selected_iso:
        sel_matches = [idx for idx in counts.index if idx[1] == selected_iso]
        if sel_matches and sel_matches[0] not in top:
            top = top[:7] + [sel_matches[0]]
    order = totals.loc[top].sort_values(ascending=True).index
    counts = counts.loc[order]
    row_totals = totals.loc[order].tolist()
    reg_names = [idx[0] for idx in counts.index]
    reg_isos = [idx[1] for idx in counts.index]
    short_names = ["S. Georgia & Sandwich Is." if r == "South Georgia and the South Sandwich Islands" else r for r in reg_names]
    fig = go.Figure()
    ds_shares = [((counts.loc[idx, "DeepSeek"] / totals.loc[idx] * 100) if totals.loc[idx] else 0.0) for idx in counts.index]
    for platform in PLATFORMS:
        p_dim = bool(active_platform and platform != active_platform)
        opacities = [0.22 if p_dim else (1.0 if (not selected_iso or code == selected_iso) else 0.30) for code in reg_isos]
        fig.add_bar(
            y=short_names, x=counts[platform].tolist(), orientation="h", name=platform,
            customdata=list(zip(reg_names, row_totals, ds_shares, reg_isos)),
            marker=dict(
                color=COLORS[platform],
                opacity=opacities,
                line=dict(color=INK, width=1.2 if (active_platform == platform) else 0),
            ),
            hovertemplate="%{customdata[0]}: %{x:,} of %{customdata[1]:,} Sessions (%{customdata[2]:.1f}% DeepSeek)<extra>%{fullData.name}</extra>",
        )
    style(fig, 440)
    fig.update_layout(barmode="stack", bargap=0.38, clickmode="event", margin=dict(l=12, r=18, t=56, b=45),
                      legend=dict(y=1.06, traceorder="normal"))
    fig.update_yaxes(automargin=True, categoryorder="array", categoryarray=short_names)
    fig.update_xaxes(title="Sample Sessions", rangemode="tozero", showgrid=True)
    return fig


def fig_query_mix(frame, selected_query=None):
    if frame.empty:
        return empty_fig(height=160)
    counts = pd.crosstab(frame.AI_Platform, frame.Query_Type).reindex(index=PLATFORMS, columns=["General", "Technical"], fill_value=0)
    counts = counts.loc[counts.sum(axis=1) > 0]
    if counts.empty:
        return empty_fig(height=160)
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for query, color in [("General", "#38bdf8"), ("Technical", "#a78bfa")]:
        vals = shares[query].tolist()
        opacity = 1.0 if (not selected_query or selected_query == query) else 0.28
        fig.add_bar(
            y=counts.index.tolist(), x=vals, name=query, orientation="h",
            marker=dict(color=color, opacity=opacity),
            customdata=[[int(n), query] for n in counts[query]],
            text=[f"{v:.1f}%" if v >= 10 else "" for v in vals],
            textposition="inside", insidetextanchor="middle",
            textfont_color="#070913",
            hovertemplate="%{y}: %{x:.1f}% (%{customdata[0]:,} Sessions)<extra>%{fullData.name}</extra>",
        )
    style(fig, 160)
    fig.update_layout(barmode="stack", bargap=0.38, clickmode="event", margin=dict(l=12, r=14, t=30, b=26))
    fig.update_yaxes(automargin=True, autorange="reversed")
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title="Share of Each Platform's Sessions", showgrid=True)
    return fig


def fig_rating_mix(frame, selected_rating=None, active_platform=None):
    if frame.empty:
        return empty_fig(height=360)
    counts = pd.crosstab(frame.User_Rating, frame.AI_Platform).reindex(index=[1, 2, 3, 4, 5], columns=PLATFORMS, fill_value=0)
    fig = go.Figure()
    for platform in PLATFORMS:
        total = counts[platform].sum()
        if not total:
            continue
        shares = counts[platform] / total * 100
        p_dim = bool(active_platform and platform != active_platform)
        opacities = [0.22 if p_dim else (1.0 if (selected_rating is None or r == selected_rating) else 0.28) for r in counts.index]
        fig.add_bar(
            x=[str(x) for x in counts.index], y=shares.tolist(), name=platform,
            marker=dict(
                color=COLORS[platform],
                opacity=opacities,
                line=dict(color=INK, width=1.6 if (active_platform == platform) else 0),
            ),
            customdata=counts[platform].tolist(),
            text=[f"{v:.1f}%" if v > 0 else "" for v in shares],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{x} Stars: %{y:.1f}% (%{customdata:,} Sessions)<extra>%{fullData.name}</extra>",
        )
    style(fig, 360)
    fig.update_layout(barmode="group", bargap=0.30, bargroupgap=0.12, clickmode="event", margin=dict(l=50, r=18, t=42, b=45))
    fig.update_xaxes(title="User Rating (Stars)", type="category")
    fig.update_yaxes(title="Share of Sessions", ticksuffix="%", range=[0, 110])
    return fig


def fig_bubble(frame, animate=True, selected_month=None, region_filtered=False, active_platform=None):
    if frame.empty:
        return empty_fig(height=380)
    dedup = frame.drop_duplicates(subset=["Date", "AI_Platform"])
    m = (dedup.groupby(["Month", "AI_Platform"])
         .agg(New=("New_Users", "mean"), Churned=("Churned_Users", "mean"), Active=("Active_Users", "mean"))
         .reset_index().sort_values("Month"))
    m = m.dropna(subset=["New", "Churned", "Active"])
    m = m[(m.New > 0) & (m.Churned > 0) & (m.Active >= 0)]
    if m.empty:
        return empty_fig("No valid adoption data in this selection.", 360)
    m["month_str"] = m["Month"].map(month_label)
    animate = bool(animate and m["Month"].nunique() > 1)
    fig = px.scatter(
        m, x="New", y="Churned", size="Active", color="AI_Platform",
        animation_frame="Month" if animate else None,
        animation_group="AI_Platform" if animate else None,
        hover_name="month_str", custom_data=["Month", "month_str", "Active", "AI_Platform"],
        log_x=True, log_y=True, size_max=45, color_discrete_map=COLORS,
        category_orders={"AI_Platform": PLATFORMS},
        range_x=[m["New"].min() * 0.8, m["New"].max() * 1.25],
        range_y=[m["Churned"].min() * 0.8, m["Churned"].max() * 1.25],
        labels={"New": "New Users per Day (Log Scale)", "Churned": "Churned Users per Day (Log Scale)",
                "Active": "Active Users"},
    )
    fig.update_xaxes(tickformat=",.0f", dtick="D2", title_standoff=10, showgrid=True)
    fig.update_yaxes(tickformat=",.0f", dtick="D2", title_standoff=10)
    bubble_hover = (
        "<b>%{customdata[1]}</b><br>"
        "New Users/Day: %{x:,.0f}<br>"
        "Churned Users/Day: %{y:,.0f}<br>"
        "Active Users: %{customdata[2]:,.0f}<extra>%{fullData.name}</extra>"
    )
    if animate and fig.layout.updatemenus:
        play_args = fig.layout.updatemenus[0].buttons[0].args[1]
        play_args["frame"]["duration"] = 650
        play_args["frame"]["redraw"] = True
        play_args["transition"] = {"duration": 350, "easing": "cubic-in-out"}
        for menu in fig.layout.updatemenus:
            menu.update(bgcolor=ELEVATED, bordercolor=LINE, font=dict(color=INK, size=11))
        for slider in fig.layout.sliders:
            slider.update(
                bgcolor=LINE, activebgcolor=PERIWINKLE, bordercolor=LINE,
                font=dict(color=MUTED, size=10),
                currentvalue=dict(prefix="Month: ", font=dict(color=LAVENDER, size=11)),
            )
            for step in slider.steps:
                step["label"] = month_label(step["label"])
        for tr in fig.data:
            p_dim = bool(active_platform and tr.name != active_platform)
            tr.update(marker_opacity=0.22 if p_dim else 0.92, hovertemplate=bubble_hover)
        for frame_obj in fig.frames:
            mo = frame_obj.name
            for tr in frame_obj.data:
                p_name = tr.name
                sub_row = m[(m["Month"] == mo) & (m["AI_Platform"] == p_name)]
                if not sub_row.empty:
                    r0 = sub_row.iloc[0]
                    tr.customdata = [[r0["Month"], r0["month_str"], float(r0["Active"]), p_name]]
                p_dim = bool(active_platform and p_name != active_platform)
                tr.update(marker_opacity=0.22 if p_dim else 0.92, hovertemplate=bubble_hover)
        for p in PLATFORMS:
            sub_p = m[m["AI_Platform"] == p].sort_values("Month")
            if len(sub_p) > 1:
                p_dim = bool(active_platform and p != active_platform)
                fig.add_trace(go.Scatter(
                    x=sub_p["New"].tolist(), y=sub_p["Churned"].tolist(),
                    mode="lines", showlegend=False, hoverinfo="skip",
                    line=dict(color=rgba(COLORS[p], 0.10 if p_dim else 0.30), width=1.6),
                ))
    if not animate:
        for p in PLATFORMS:
            sub_p = m[m["AI_Platform"] == p].sort_values("Month")
            if len(sub_p) > 1:
                p_dim = bool(active_platform and p != active_platform)
                fig.add_trace(go.Scatter(
                    x=sub_p["New"].tolist(), y=sub_p["Churned"].tolist(),
                    mode="lines", showlegend=False, hoverinfo="skip",
                    line=dict(color=rgba(COLORS[p], 0.12 if p_dim else 0.35), width=1.6),
                ))
        for tr in fig.data:
            if tr.mode == "lines":
                continue
            p_dim = bool(active_platform and tr.name != active_platform)
            cd_list = [] if tr.customdata is None else tr.customdata
            months_tr = [cd[0] for cd in cd_list]
            if p_dim:
                opacities = 0.18
                line_widths = 0.5
                line_colors = BG
            elif selected_month:
                opacities = [0.95 if mo == selected_month else 0.25 for mo in months_tr]
                line_widths = [2 if mo == selected_month else 1 for mo in months_tr]
                line_colors = [INK if mo == selected_month else BG for mo in months_tr]
            else:
                opacities = 0.92 if active_platform else 0.85
                line_widths = 1.6 if active_platform else 1
                line_colors = INK if active_platform else BG
            tr.update(
                marker_opacity=opacities,
                marker_line_width=line_widths,
                marker_line_color=line_colors,
                hovertemplate=bubble_hover,
            )
    x_lo, x_hi = m["New"].min() * 0.8, m["New"].max() * 1.25
    y_lo, y_hi = m["Churned"].min() * 0.8, m["Churned"].max() * 1.25
    diag_lo, diag_hi = max(x_lo, y_lo), min(x_hi, y_hi)
    if diag_hi > diag_lo:
        fig.add_shape(type="line", x0=diag_lo, y0=diag_lo, x1=diag_hi, y1=diag_hi,
                      line=dict(color=LINE, width=1.2, dash="dot"))
    style(fig, 380)
    fig.update_layout(clickmode="event", margin=dict(l=60, r=20, t=30, b=90 if animate else 65))
    return fig


def benchmark_results(frame, min_acc=80.0, max_speed=3.0, min_rating=4, require_no_corr=False, active_platform=None):
    rows = []
    for p, cls in [("ChatGPT", "metric-cg"), ("DeepSeek", "metric-ds")]:
        sub = frame[frame["AI_Platform"] == p] if not frame.empty else frame
        eligible = sub.dropna(subset=["Accuracy_Pct"])
        n_el = len(eligible)
        if n_el == 0:
            rate, n_pass = 0.0, 0
        else:
            mask = (
                (eligible["Accuracy_Pct"] >= min_acc)
                & (eligible["Response_Speed_sec"] <= max_speed)
                & (eligible["User_Rating"] >= min_rating)
            )
            if require_no_corr:
                mask = mask & (eligible["Correction_Needed"] == 0)
            n_pass = int(mask.sum())
            rate = n_pass / n_el * 100
        is_selected = active_platform == p
        is_dimmed = bool(active_platform and active_platform != p)
        card_style = {
            "borderTop": f"3px solid {COLORS[p]}",
            "opacity": "0.42" if is_dimmed else "1",
        }
        if is_selected:
            card_style["border"] = f"1.5px solid {COLORS[p]}"
            card_style["borderTop"] = f"3px solid {COLORS[p]}"
            card_style["boxShadow"] = f"0 0 18px {rgba(COLORS[p], 0.35)}"
        rows.append(html.Div([
            html.Div([
                html.Span(f"{p} Pass Rate", className=f"bench-platform-name {cls}"),
                html.Span(f"{rate:.1f}%", className="bench-pct"),
            ], className="bench-bar-header"),
            html.Div(
                f"{n_pass:,} Qualifying of {n_el:,} Eligible Sessions"
                + (" (No Sessions in Current Filter)" if n_el == 0 else ""),
                className="bench-sub"
            ),
        ], className="bench-platform-card", style=card_style))
    return rows


def _kpi_stat(d, total_n, spec, p, region_filtered=False):
    kind = spec["kind"]
    n = len(d)
    low_flag = " · Low n" if 0 < n < 30 else ""
    if kind == "count":
        return f"{n:,}", n == 0, False, f"{p}: {n:,} Sessions{low_flag}"
    if kind == "share_total":
        if n == 0 or total_n == 0:
            return "—", True, False, f"{p}: {spec['label']}"
        v = n / total_n * 100
        return f"{v:.1f}%", False, 0 < n < 30, f"{p}: {n:,} of {total_n:,} Sessions{low_flag}"
    if kind == "nunique":
        if n == 0:
            return "—", True, False, f"{p}: {spec['label']}"
        u = int(d[spec["col"]].nunique(dropna=True))
        return f"{u:,}", u == 0, 0 < n < 30, f"{p}: {u:,} {spec['label']} (n={n:,}{low_flag})"
    if kind == "share_match":
        if n == 0:
            return "—", True, False, f"{p}: {spec['label']}"
        v = d[spec["col"]].isin(spec["match"]).mean() * 100
        return f"{v:.1f}%", False, 0 < n < 30, f"{p}: {spec['label']} (n={n:,}{low_flag})"
    if kind in ("dedup_mean", "dedup_net_growth"):
        if region_filtered:
            return "Global Only", True, False, f"{p}: Daily adoption figures are global platform totals"
        if n == 0:
            return "—", True, False, f"{p}: {spec['label']}"
        dedup = d.drop_duplicates(subset=["Date"])
        days = len(dedup)
        if kind == "dedup_net_growth":
            v = (dedup["New_Users"] - dedup["Churned_Users"]).mean()
            sign = "+" if v > 0 else ""
            return f"{sign}{v:,.0f}", False, days < 10, f"{p}: Mean Daily Net User Growth Across {days:,} Days"
        v = dedup[spec["col"]].mean()
        return f"{v:{spec['fmt']}}", False, days < 10, f"{p}: Mean Across {days:,} Unique Platform-Days"
    valid = d[spec["col"]].dropna()
    vn = len(valid)
    v = valid.mean()
    if pd.isna(v):
        return "—", True, False, f"{p}: {spec['label']} (n=0)"
    missing = n - vn
    miss_note = f", {missing:,} Missing Excluded" if missing > 0 else ""
    low_v = 0 < vn < 30
    return f"{v:{spec['fmt']}}{spec.get('suffix', '')}", False, low_v, f"{p}: {spec['label']} (n={vn:,}{miss_note}{' · Low n' if low_v else ''})"


PAGE_KPIS = {
    "overview": [
        {"label": "Total Sessions", "kind": "count", "sub": "Filtered Sample Volume", "accent": ICE},
        {"label": "Sample Share", "kind": "share_total", "sub": "Platform Traffic Split", "accent": PERIWINKLE},
        {"label": "Regions Covered", "kind": "nunique", "col": "Region", "sub": "Active Geographic Markets", "accent": "#60a5fa"},
        {"label": "Active Users (Global)", "kind": "dedup_mean", "col": "Active_Users", "fmt": ",.0f", "sub": "Mean Cohort Active Base", "accent": LAVENDER},
        {"label": "Net User Growth / Day", "kind": "dedup_net_growth", "sub": "New Minus Churned Users", "accent": "#38bdf8"},
    ],
    "prompts": [
        {"label": "Total Sessions", "kind": "count", "sub": "Prompt Workload Sample", "accent": ICE},
        {"label": "Technical Share", "kind": "share_match", "col": "Query_Type", "match": ("Technical",), "sub": "Coding & Technical Queries", "accent": PERIWINKLE},
        {"label": "Topics Covered", "kind": "nunique", "col": "Topic_Category", "sub": "Distinct Prompt Categories", "accent": "#60a5fa"},
        {"label": "Avg Input Words", "kind": "mean", "col": "Input_Text_Length", "fmt": ".1f", "sub": "Prompt Length per Turn", "accent": LAVENDER},
        {"label": "Avg Response Tokens", "kind": "mean", "col": "Response_Tokens", "fmt": ".0f", "sub": "Output Token Volume", "accent": "#38bdf8"},
    ],
    "performance": [
        {"label": "First-Try Accuracy", "kind": "mean", "col": "Accuracy_Pct", "fmt": ".1f", "suffix": "%", "sub": "Mean Response Precision", "accent": "#60a5fa"},
        {"label": "Correction Rate", "kind": "mean", "col": "Correction_Pct", "fmt": ".1f", "suffix": "%", "sub": "Queries Needing Follow-Up", "accent": AMBER},
        {"label": "Response Speed", "kind": "mean", "col": "Response_Speed_sec", "fmt": ".2f", "suffix": " sec", "sub": "Average Generation Time", "accent": ICE},
        {"label": "Fast / Instant Share", "kind": "share_match", "col": "Response_Time_Category", "match": ("Fast", "Instant"), "sub": "Low-Latency Responses", "accent": PERIWINKLE},
        {"label": "Support Tickets", "kind": "mean", "col": "Customer_Support_Interactions", "fmt": ".2f", "sub": "Mean Escalations per User", "accent": LAVENDER},
    ],
    "experience": [
        {"label": "Avg User Rating", "kind": "mean", "col": "User_Rating", "fmt": ".2f", "suffix": " / 5", "sub": "Overall CSAT Satisfaction", "accent": LAVENDER},
        {"label": "5-Star Review Share", "kind": "share_match", "col": "User_Rating", "match": (5,), "sub": "Top-Rated Interactions", "accent": "#38bdf8"},
        {"label": "Return Frequency", "kind": "mean", "col": "User_Return_Frequency", "fmt": ".2f", "sub": "Repeat Session Stickiness", "accent": ICE},
        {"label": "Avg Session Length", "kind": "mean", "col": "Session_Duration_sec", "fmt": ".1f", "suffix": " sec", "sub": "Engagement Duration", "accent": PERIWINKLE},
    ],
}


def kpi_block(frame, page="overview", region_filtered=False):
    groups = {p: frame[frame.AI_Platform == p] for p in PLATFORMS}
    specs = PAGE_KPIS.get(page, PAGE_KPIS["overview"])
    total_n = len(frame)
    blocks = []
    for spec in specs:
        rows = []
        for p, cls in [("ChatGPT", "metric-cg"), ("DeepSeek", "metric-ds")]:
            value, empty, low_n, tip = _kpi_stat(groups[p], total_n, spec, p, region_filtered=region_filtered)
            num_children = [html.Span(value, className="metric-num")]
            if low_n:
                num_children.append(html.Span("Low n", className="metric-flag", title=tip))
            rows.append(
                html.Div(
                    [html.Span(className="swatch"), *num_children],
                    className="metric-value " + cls + (" is-empty" if empty else ""),
                    title=tip,
                )
            )
        blocks.append(
            html.Div(
                [
                    html.Div(spec["label"], className="metric-label"),
                    html.Div(rows, className="kpi-pair"),
                    html.Div(spec.get("sub", ""), className="kpi-sub"),
                ],
                className="kpi-card-nb",
                style={"borderTop": f"3px solid {spec.get('accent', PERIWINKLE)}"},
            )
        )
    return [html.Div(blocks, className=f"metric-grid metric-grid-{len(specs)}")]


FILTER_LABELS = {
    'Month': 'Month', 'ISO3': 'Region', 'AI_Platform': 'AI Platform', 'AI_Model_Version': 'Model Version',
    'Topic_Category': 'Topic Category', 'Query_Type': 'Query Type', 'Language': 'Language',
    'Device_Type': 'Device Type', 'User_Rating': 'User Rating', 'Correction_Needed': 'Correction Needed',
}
MODEL_VERSIONS = sorted(df["AI_Model_Version"].dropna().unique().tolist())
PLATFORM_MODELS = df.groupby("AI_Platform")["AI_Model_Version"].first().to_dict()
REGION_NAMES = dict(zip(df.ISO3, df.Region))
REGION_CODES = dict(zip(df.Region, df.ISO3))
FILTER_VALUES = {col: set(df[col].dropna().tolist()) for col in FILTER_LABELS}
PLATFORM_LEGEND_CHARTS = {'trend', 'segment', 'radar', 'region_counts', 'rating_mix', 'bubble'}


def click_selection(name, point, segment):
    x, y = point.get('x'), point.get('y')
    out = {}
    if name == 'map':
        out = {'ISO3': point.get('location')}
    elif name == 'region_counts':
        cd = point.get('customdata')
        if isinstance(cd, (list, tuple)) and len(cd) >= 4 and cd[3] in FILTER_VALUES['ISO3']:
            out = {'ISO3': cd[3]}
        else:
            reg_name = cd[0] if isinstance(cd, (list, tuple)) and cd else (cd or y)
            out = {'ISO3': REGION_CODES.get(reg_name)}
    elif name == 'radar':
        cd = point.get('customdata')
        plat = None
        if isinstance(cd, (list, tuple)) and cd and cd[0] in FILTER_VALUES['AI_Platform']:
            plat = cd[0]
        elif point.get('curveNumber') in (0, 1):
            plat = PLATFORMS[point['curveNumber']]
        if plat:
            out = {'AI_Platform': plat}
    elif name == 'segment':
        if segment in SEGMENTS:
            cd = point.get('customdata')
            if isinstance(cd, (list, tuple)) and len(cd) >= 2 and cd[1] in FILTER_VALUES.get(segment, ()):
                val = cd[1]
            elif isinstance(cd, (list, tuple)) and len(cd) >= 3 and cd[2] in FILTER_VALUES.get(segment, ()):
                val = cd[2]
            else:
                val = x if x in FILTER_VALUES.get(segment, ()) else y
            out = {segment: val}
    elif name in ('trend', 'correction_trend'):
        out = {'Month': x}
    elif name == 'rating_mix':
        try:
            out = {'User_Rating': int(x)}
        except (TypeError, ValueError):
            return {}
    elif name == 'query_mix':
        custom = point.get('customdata')
        if isinstance(custom, (tuple, list)) and len(custom) > 1:
            out = {'Query_Type': custom[1]}
        elif point.get('curveNumber') in (0, 1):
            out = {'Query_Type': ['General', 'Technical'][point['curveNumber']]}
    elif name == 'gap':
        if x in FILTER_VALUES['Device_Type'] and y in FILTER_VALUES['Language']:
            out = {'Language': y, 'Device_Type': x}
    elif name == 'bubble':
        custom = point.get('customdata')
        ht = point.get('hovertext')
        mo = None
        plat = None
        if isinstance(custom, (list, tuple)) and custom:
            mo = custom[0]
            if len(custom) >= 4 and custom[3] in FILTER_VALUES['AI_Platform']:
                plat = custom[3]
        if not mo and isinstance(ht, str):
            mo = MONTH_BY_LABEL.get(ht, ht)
        if not plat and point.get('curveNumber') in (0, 1):
            plat = PLATFORMS[point['curveNumber']]
        if mo in FILTER_VALUES['Month']:
            out['Month'] = mo
        if plat in FILTER_VALUES['AI_Platform']:
            out['AI_Platform'] = plat
    elif name == 'sankey':
        custom = point.get('customdata')
        label = point.get('label')
        if isinstance(custom, (list, tuple)):
            if len(custom) >= 7:
                out = {custom[3]: custom[4]}
            elif len(custom) >= 2 and custom[0] in FILTER_VALUES:
                out = {custom[0]: custom[1]}
        if not out and isinstance(label, str):
            if label in PLATFORMS:
                out = {'AI_Platform': label}
            elif label in FILTER_VALUES['Topic_Category']:
                out = {'Topic_Category': label}
            elif label.endswith(' Stars'):
                try:
                    out = {'User_Rating': int(label.split()[0])}
                except ValueError:
                    return {}
            elif label in ('Needed a Correction', 'No Correction Recorded'):
                out = {'Correction_Needed': int(label == 'Needed a Correction')}
    if not out or any(k not in FILTER_VALUES or not isinstance(v, (str, int, float, bool)) or v not in FILTER_VALUES[k] for k, v in out.items()):
        return {}
    return out


def filter_key(months, state):
    lo, hi = map(int, months)
    lo = max(0, min(lo, len(MONTHS) - 1))
    hi = max(lo, min(hi, len(MONTHS) - 1))
    filters = []
    for col, item in (state or {}).items():
        if col not in FILTER_VALUES or not isinstance(item, dict):
            continue
        value = item.get('value')
        if isinstance(value, (str, int, float, bool)) and value in FILTER_VALUES[col]:
            if col == 'Month' and value not in MONTHS[lo:hi + 1]:
                continue
            filters.append((col, value))
    return lo, hi, tuple(sorted(filters))


@lru_cache(maxsize=24)
def cross_frame(key):
    lo, hi, filters = key
    frame = df[df.Month.isin(MONTHS[lo:hi + 1])]
    for col, value in filters:
        frame = frame[frame[col] == value]
    return frame


def chart_spec(name, key, state, metric, segment, animate, globe_metric='share', sankey_pct=False):
    lo, hi, filters = key
    chosen = dict(filters)
    active_p = chosen.get('AI_Platform')
    ignore = {col for col, _ in filters if state.get(col, {}).get('source') == name}
    if name in ('trend', 'correction_trend', 'bubble'):
        ignore.add('Month')
    if name in ('map', 'region_counts', 'bubble'):
        ignore.add('ISO3')
    if name == 'map':
        ignore.add('globe_metric')
    if name == 'segment':
        ignore.add(segment)
    if name == 'query_mix':
        ignore.add('Query_Type')
    if name == 'rating_mix':
        ignore.add('User_Rating')
    if name == 'sankey':
        ignore.update({'AI_Platform', 'Topic_Category', 'User_Rating', 'Correction_Needed'})
    if name in ('segment', 'rating_mix', 'region_counts', 'bubble'):
        ignore.add('AI_Platform')
    k = (lo, hi, tuple((col, val) for col, val in filters if col not in ignore))
    metric = metric if name in ('trend', 'segment', 'gap') else None
    seg = segment if name == 'segment' else None
    if name in ('map', 'region_counts'):
        selected = (chosen.get('ISO3'), globe_metric or 'share') if name == 'map' else (chosen.get('ISO3'), active_p)
    elif name in ('trend', 'correction_trend'):
        selected = (chosen.get('Month'), active_p)
    elif name == 'segment':
        selected = (chosen.get(segment), active_p)
    elif name == 'query_mix':
        selected = chosen.get('Query_Type')
    elif name == 'rating_mix':
        selected = (chosen.get('User_Rating'), active_p)
    elif name == 'gap':
        selected = (chosen.get('Language'), chosen.get('Device_Type')) if ('Language' in chosen and 'Device_Type' in chosen) else None
    elif name == 'sankey':
        sankey_sel = tuple((c, chosen[c]) for c in ('AI_Platform', 'Topic_Category', 'User_Rating', 'Correction_Needed') if c in chosen) or None
        selected = (sankey_sel, bool(sankey_pct))
    elif name == 'bubble':
        selected = (bool(animate), chosen.get('Month'), 'ISO3' in chosen, active_p)
    elif name == 'radar':
        selected = (lo, hi, tuple((col, val) for col, val in filters if col != 'AI_Platform'))
    else:
        selected = None
    return name, k, metric, seg, selected


@lru_cache(maxsize=40)
def cross_chart(name, key, metric=None, segment=None, selected=None):
    frame = cross_frame(key)
    if name == 'trend':
        sel_m, act_p = selected if isinstance(selected, tuple) else (selected, None)
        fig = fig_trend(frame, metric, sel_m, active_platform=act_p)
    elif name == 'segment':
        sel_v, act_p = selected if isinstance(selected, tuple) else (selected, None)
        fig = fig_segment(frame, metric, segment, sel_v, active_platform=act_p)
    elif name == 'gap':
        fig = fig_gap(frame, metric, selected)
    elif name == 'bubble':
        if isinstance(selected, tuple) and len(selected) >= 4:
            anim, sel_month, reg_flt, act_p = selected[0], selected[1], selected[2], selected[3]
        elif isinstance(selected, tuple) and len(selected) >= 3:
            anim, sel_month, reg_flt, act_p = selected[0], selected[1], selected[2], None
        elif isinstance(selected, tuple):
            anim, sel_month, reg_flt, act_p = selected[0], selected[1], False, None
        else:
            anim, sel_month, reg_flt, act_p = bool(selected), None, False, None
        fig = fig_bubble(frame, animate=anim, selected_month=sel_month, region_filtered=reg_flt, active_platform=act_p)
    elif name == 'region_counts':
        sel_iso, act_p = selected if isinstance(selected, tuple) else (selected, None)
        fig = fig_region_counts(frame, selected_iso=sel_iso, active_platform=act_p)
    elif name == 'query_mix':
        fig = fig_query_mix(frame, selected_query=selected)
    elif name == 'rating_mix':
        sel_r, act_p = selected if isinstance(selected, tuple) else (selected, None)
        fig = fig_rating_mix(frame, selected_rating=sel_r, active_platform=act_p)
    elif name == 'sankey':
        if isinstance(selected, tuple) and len(selected) == 2 and (selected[0] is None or isinstance(selected[0], tuple)) and isinstance(selected[1], bool):
            s_flt, s_pct = selected
        else:
            s_flt, s_pct = selected, False
        fig = fig_sankey(frame, selected_filters=s_flt, pct_mode=s_pct)
    elif name == 'map':
        iso_sel = selected[0] if isinstance(selected, tuple) else selected
        gm = selected[1] if isinstance(selected, tuple) and len(selected) > 1 else 'share'
        fig = fig_map(frame, globe_metric=gm, selected_iso=iso_sel)
        fig.update_layout(
            uirevision=f"map-{iso_sel or 'all'}-{gm}",
            transition_duration=0,
            clickmode="event",
            hoverlabel=dict(bgcolor=ELEVATED, bordercolor=PERIWINKLE, font=dict(color=INK, size=12)),
        )
        return fig
    elif name == 'radar':
        bench = cross_frame(selected) if isinstance(selected, tuple) else None
        fig = fig_radar(frame, benchmark_frame=bench)
        fig.update_layout(
            uirevision=f"radar-{frame['AI_Platform'].nunique()}-{len(frame)}",
            transition_duration=0,
            clickmode="event",
            hoverlabel=dict(bgcolor=ELEVATED, bordercolor=PERIWINKLE, font=dict(color=INK, size=12)),
        )
        return fig
    else:
        raise ValueError(name)
    rev = f"query_mix-{selected or 'all'}" if name == "query_mix" else name
    fig.update_layout(
        uirevision=rev,
        transition_duration=0,
        clickmode="event",
        hoverlabel=dict(bgcolor=ELEVATED, bordercolor=PERIWINKLE, font=dict(color=INK, size=12)),
    )
    if name in ("segment", "rating_mix"):
        fig.update_layout(bargap=0.32, bargroupgap=0.12)
    return fig


app = Dash(__name__, title='ChatGPT and DeepSeek', update_title=None,
           suppress_callback_exceptions=True)
server = app.server

app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
        <script>
            window.dccFunctions = window.dccFunctions || {};
            window.dccFunctions.monthLabel = function(idx) {
                var labels = """ + json.dumps([month_label(m) for m in MONTHS]) + """;
                return labels[idx] !== undefined ? labels[idx] : idx;
            };
        </script>
        <style>
            * { box-sizing: border-box; }
            body {
                margin: 0;
                background-color: #070913;
                color: #f1f5f9;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            }
            .shell { min-height: 100vh; background-color: #070913; }
            .site-header {
                background-color: #0c1021;
                border-bottom: 1px solid #222c4f;
                padding: 14px 28px;
                position: sticky;
                top: 0;
                z-index: 100;
            }
            .nav-inner {
                max-width: 1440px;
                margin: 0 auto;
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 16px;
            }
            .brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 18px; }
            .brand-title:first-child { color: #38bdf8; }
            .brand-title:last-child { color: #a78bfa; }
            .brand-cross { color: #94a3b8; font-weight: 500; font-size: 14px; }
            .nav-list { display: flex; gap: 8px; flex-wrap: wrap; }
            .nav-input { display: none; }
            .nav-item {
                cursor: pointer;
                padding: 8px 16px;
                border-radius: 8px;
                background-color: #11162b;
                border: 1px solid #222c4f;
                color: #94a3b8;
                font-size: 13px;
                font-weight: 600;
                transition: all 0.2s ease;
            }
            .nav-item:hover { color: #c4b5fd; background-color: #18203c; }
            .nav-item:has(.nav-input:checked) {
                background-color: #18203c;
                color: #c4b5fd;
                border-color: #818cf8;
                box-shadow: 0 0 0 1px #818cf8;
            }
            .platform-key { display: flex; gap: 8px; font-size: 13px; font-weight: 600; }
            .key-item { display: flex; align-items: center; gap: 6px; color: #f1f5f9; }
            .key-btn {
                background: #11162b;
                border: 1px solid #222c4f;
                border-radius: 8px;
                padding: 6px 12px;
                cursor: pointer;
                font-family: inherit;
                font-size: 13px;
                font-weight: 600;
                transition: all 0.15s ease;
            }
            .key-btn:hover { background-color: #18203c; border-color: #818cf8; }
            .key-btn.is-selected {
                background-color: #253159;
                border-color: #a78bfa;
                color: #f1f5f9;
                box-shadow: 0 0 12px rgba(167, 139, 250, 0.45);
            }
            .key-btn.is-selected-cg {
                background-color: #172a45;
                border-color: #38bdf8;
                color: #f1f5f9;
                box-shadow: 0 0 12px rgba(56, 189, 248, 0.45);
            }
            .key-btn.is-dimmed { opacity: 0.35; }
            .key-swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
            .key-cg { background-color: #38bdf8; }
            .key-ds { background-color: #a78bfa; }
            .main { max-width: 1440px; margin: 0 auto; padding: 20px 28px 36px 28px; }
            .page-hero {
                display: flex;
                justify-content: space-between;
                align-items: flex-end;
                flex-wrap: wrap;
                gap: 12px;
                margin-bottom: 14px;
            }
            .eyebrow { font-size: 11px; font-weight: 700; letter-spacing: 0.08em; color: #7dd3fc; margin-bottom: 4px; }
            #page-title { margin: 0; font-size: 26px; font-weight: 700; color: #f1f5f9; }
            .hero-meta { text-align: right; }
            .sample-count { display: block; font-size: 15px; font-weight: 700; color: #c4b5fd; }
            .status { font-size: 12px; color: #94a3b8; }
            .selection-bar {
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 12px;
                padding: 10px 14px;
                background-color: #0c1021;
                border: 1px solid #222c4f;
                border-radius: 10px;
                margin-bottom: 14px;
            }
            .active-filters { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
            .filter-neutral { font-size: 12.5px; color: #94a3b8; font-weight: 500; }
            .filter-chip {
                display: inline-flex;
                align-items: center;
                gap: 6px;
                background-color: #18203c;
                border: 1px solid #818cf8;
                color: #c4b5fd;
                padding: 4px 10px;
                border-radius: 16px;
                font-size: 12px;
                font-weight: 600;
            }
            .filter-chip-remove {
                background: none;
                border: none;
                color: #7dd3fc;
                cursor: pointer;
                font-size: 14px;
                line-height: 1;
                padding: 0 2px;
            }
            .reset {
                background-color: #18203c;
                color: #c4b5fd;
                border: 1px solid #818cf8;
                border-radius: 8px;
                padding: 6px 14px;
                font-size: 12px;
                font-weight: 600;
                cursor: pointer;
            }
            .reset:hover { background-color: #253159; }
            .controls-bar {
                display: flex;
                flex-wrap: wrap;
                gap: 8px 18px;
                align-items: flex-end;
                background-color: #11162b;
                border: 1px solid #222c4f;
                border-radius: 12px;
                padding: 12px 16px;
                margin-bottom: 16px;
            }
            .ctl { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
            .ctl label { font-size: 11.5px; font-weight: 600; color: #7dd3fc; }
            .region-ctl, .topic-ctl { min-width: 155px; }
            .animation-ctl { padding-bottom: 5px; }
            .date-ctl { flex: 1 1 100%; padding: 2px 12px 10px 6px; }
            .month-range { padding-bottom: 12px !important; }
            .choice-list { display: flex; flex-wrap: wrap; gap: 6px; }
            .choice-item {
                background-color: #18203c;
                border: 1px solid #2b3863;
                color: #f1f5f9;
                border-radius: 7px;
                padding: 6px 11px;
                font-size: 12px;
                font-weight: 600;
                cursor: pointer;
                display: inline-flex;
                align-items: center;
                gap: 6px;
            }
            .choice-item:hover { background-color: #253159; }
            .choice-item.is-selected {
                background-color: #253159;
                border-color: #a78bfa;
                color: #f1f5f9;
                box-shadow: 0 0 10px rgba(167, 139, 250, 0.35);
            }
            .choice-sub { font-size: 10.5px; color: #94a3b8; font-weight: 400; }
            .Select-control, .dash-dropdown {
                background-color: #18203c !important;
                border: 1px solid #2b3863 !important;
                color: #f1f5f9 !important;
                border-radius: 8px !important;
            }
            .Select-value-label, .Select-placeholder, .Select-input > input,
            .dash-dropdown-value, .dash-dropdown-placeholder { color: #f1f5f9 !important; }
            .Select-clear, .dash-dropdown-clear, .dash-dropdown-trigger { color: #94a3b8 !important; }
            .Select-clear:hover, .dash-dropdown-clear:hover { color: #f1f5f9 !important; }
            .Select-menu-outer, .dash-dropdown-menu, .VirtualizedSelectOption, .dash-dropdown-option {
                background-color: #18203c !important;
                color: #f1f5f9 !important;
            }
            .VirtualizedSelectFocusedOption, .dash-dropdown-option:hover { background-color: #253159 !important; }

            input[type="number"], input[type="text"], .dash-slider-input {
                background-color: #18203c !important;
                color: #f1f5f9 !important;
                border: 1px solid #818cf8 !important;
                border-radius: 6px !important;
                font-family: 'Inter', sans-serif !important;
                font-size: 12px !important;
                font-weight: 700 !important;
                padding: 4px 6px !important;
                text-align: center !important;
                width: 54px !important;
                height: 28px !important;
            }
            input[type="checkbox"] {
                accent-color: #818cf8 !important;
                width: 16px !important;
                height: 16px !important;
                cursor: pointer !important;
            }
            .rc-slider-rail, .dash-slider-rail { background-color: #222c4f !important; height: 5px !important; }
            .rc-slider-track, .dash-slider-track { background-color: #818cf8 !important; height: 5px !important; }
            .rc-slider-handle, .dash-slider-thumb {
                background-color: #c4b5fd !important;
                border: 2px solid #818cf8 !important;
                width: 15px !important;
                height: 15px !important;
                box-shadow: 0 0 0 3px rgba(129, 140, 248, 0.25) !important;
            }
            .rc-slider-dot, .dash-slider-dot {
                background-color: #18203c !important;
                border-color: #4f5d95 !important;
            }
            .rc-slider-dot-active, .dash-slider-dot-active { border-color: #a78bfa !important; }
            .rc-slider-mark-text, .dash-slider-mark-label, .dash-slider-mark {
                color: #cbd5e1 !important;
                font-size: 11px !important;
                font-weight: 600 !important;
            }
            .rc-slider-mark-text-active, .dash-slider-mark-label-active { color: #c4b5fd !important; font-weight: 700 !important; }
            .rc-slider-tooltip-inner, .dash-slider-tooltip, [class*="slider-tooltip"] {
                background-color: #18203c !important;
                color: #f1f5f9 !important;
                border: 1px solid #818cf8 !important;
                border-radius: 6px !important;
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5) !important;
                font-size: 11.5px !important;
                font-weight: 600 !important;
                padding: 3px 8px !important;
            }
            .rc-slider-tooltip-arrow { border-top-color: #818cf8 !important; }

            .kpis { margin-bottom: 20px; }
            .metric-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
                gap: 16px;
            }
            .kpi-card-nb {
                background: linear-gradient(180deg, #18203c 0%, #11162b 100%);
                border: 1px solid #222c4f;
                border-radius: 14px;
                padding: 15px 16px;
                box-shadow: 0 6px 24px rgba(3, 5, 14, 0.55);
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                gap: 8px;
                transition: opacity 0.2s ease, border-color 0.2s ease;
            }
            .metric-label { font-size: 12px; font-weight: 600; color: #94a3b8; letter-spacing: 0.02em; }
            .kpi-pair { display: flex; flex-direction: column; gap: 6px; }
            .metric-value { display: flex; align-items: center; gap: 8px; font-size: 20px; font-weight: 700; color: #f1f5f9; }
            .metric-value.is-empty { color: #64748b; font-size: 16px; }
            .swatch { width: 4px; height: 18px; border-radius: 2px; display: inline-block; }
            .metric-cg .swatch { background-color: #38bdf8; }
            .metric-ds .swatch { background-color: #a78bfa; }
            .metric-flag { font-size: 10px; background: #253159; color: #c4b5fd; padding: 2px 6px; border-radius: 4px; }
            .kpi-sub { font-size: 11.5px; color: #7dd3fc; font-weight: 500; }
            .chapter-layout {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 18px;
                align-items: stretch;
            }
            .prompts-layout {
                grid-template-columns: 1.45fr 1fr;
                grid-template-rows: auto auto;
                gap: 16px;
            }
            .prompts-layout .panel-sankey {
                grid-column: 1;
                grid-row: 1 / 3;
            }
            .prompts-layout .panel-sankey .chart,
            .prompts-layout .panel-sankey .js-plotly-plot {
                height: 370px !important;
            }
            .prompts-layout .panel-query_mix {
                grid-column: 2;
                grid-row: 1;
            }
            .prompts-layout .panel-segment {
                grid-column: 2;
                grid-row: 2;
            }
            @media (max-width: 960px) {
                .chapter-layout, .prompts-layout { grid-template-columns: 1fr; grid-template-rows: auto; }
                .prompts-layout .panel-sankey,
                .prompts-layout .panel-query_mix,
                .prompts-layout .panel-segment { grid-column: 1; grid-row: auto; }
            }
            .panel {
                background-color: #11162b;
                border: 1px solid #222c4f;
                border-radius: 14px;
                padding: 16px 18px;
                box-shadow: 0 6px 24px rgba(3, 5, 14, 0.55);
                min-width: 0;
                width: 100%;
                overflow: hidden;
                transition: border-color 0.2s ease, box-shadow 0.2s ease;
            }
            .panel.highlight-ds {
                border-color: #a78bfa !important;
                box-shadow: 0 0 0 1px rgba(167, 139, 250, 0.45), 0 8px 28px rgba(167, 139, 250, 0.16) !important;
            }
            .panel.highlight-cg {
                border-color: #38bdf8 !important;
                box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.45), 0 8px 28px rgba(56, 189, 248, 0.16) !important;
            }
            .chart-stage, .chart, .js-plotly-plot, .plot-container, .svg-container {
                width: 100% !important;
                max-width: 100% !important;
            }
            .panel-bubble, .panel-trend { grid-column: 1 / -1; }
            .chart-heading {
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 8px;
                margin-bottom: 8px;
            }
            .chart-heading h2, .panel-h2 { margin: 0; font-size: 15.5px; font-weight: 700; color: #c4b5fd; }
            .chart-heading-right { display: flex; align-items: center; gap: 10px; }
            .chart-hint { font-size: 11.5px; color: #94a3b8; }
            .sankey-tools { display: flex; gap: 6px; flex-wrap: wrap; }
            .sankey-tool {
                background-color: #18203c;
                border: 1px solid #2b3863;
                color: #f1f5f9;
                border-radius: 6px;
                padding: 4px 9px;
                font-size: 11.5px;
                font-weight: 600;
                cursor: pointer;
            }
            .sankey-tool.is-selected, .sankey-tool:hover { border-color: #818cf8; color: #c4b5fd; background-color: #253159; }
            .bench-controls {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 14px 16px;
                margin: 6px 0 14px 0;
            }
            .bench-row {
                background-color: #0c1021;
                border: 1px solid #1b2340;
                border-radius: 10px;
                padding: 12px 14px 20px 14px;
                min-width: 0;
            }
            .bench-row-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 10px;
            }
            .bench-row-header label { font-size: 12px; font-weight: 600; color: #7dd3fc; margin: 0; }
            .bench-val-pill {
                font-size: 11.5px;
                font-weight: 700;
                color: #c4b5fd;
                background-color: #18203c;
                border: 1px solid #2b3863;
                padding: 2px 8px;
                border-radius: 6px;
            }
            .bench-results {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 14px;
                min-height: 92px;
                margin-top: 12px;
            }
            .bench-platform-card {
                background-color: #18203c;
                border: 1px solid #2b3863;
                border-radius: 10px;
                padding: 14px 16px;
                display: flex;
                flex-direction: column;
                justify-content: center;
                transition: all 0.2s ease;
            }
            .bench-bar-header { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px; }
            .bench-platform-name { font-size: 13px; font-weight: 700; }
            .bench-platform-name.metric-cg { color: #38bdf8; }
            .bench-platform-name.metric-ds { color: #a78bfa; }
            .bench-pct { font-size: 24px; font-weight: 700; color: #f1f5f9; }
            .bench-sub { font-size: 11.5px; color: #94a3b8; }
            .animation-toggle { font-size: 12.5px; color: #f1f5f9; font-weight: 600; margin-top: 0; display: flex; align-items: center; gap: 6px; }
            .animation-toggle label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; color: #f1f5f9 !important; }
            .foot { margin-top: 28px; text-align: center; font-size: 12px; color: #94a3b8; }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

PAGES = {
    'overview': ('Overview', 'Usage Across Regions'),
    'prompts': ('Prompts', 'What Users Ask'),
    'performance': ('Performance', 'Response Quality'),
    'experience': ('Experience', 'Which AI Suits You?'),
}

CONFIG = {'displaylogo': False, 'displayModeBar': False, 'scrollZoom': False, 'responsive': True}
FULL = [0, len(MONTHS) - 1]
REGION_OPTIONS = [
    {'label': str(REGION_NAMES[code]), 'value': code}
    for code in sorted(FILTER_VALUES['ISO3'], key=lambda code: str(REGION_NAMES[code]).casefold())
]
TOPIC_OPTIONS = [{'label': t, 'value': t} for t in sorted(FILTER_VALUES['Topic_Category'], key=str.casefold)]

TITLES = {
    'map': 'DeepSeek Share of Sessions by Region',
    'region_counts': 'Largest Regional Samples',
    'sankey': 'From Platform to Outcome',
    'query_mix': 'General and Technical Queries',
    'radar': 'Performance Profile',
    'rating_mix': 'Rating Distribution',
    'bubble': 'New and Churned Users',
}

NOTES = {
    'map': 'Click a country to filter and zoom the globe.',
    'region_counts': 'Click a region or legend item to filter.',
    'sankey': 'Click a platform, topic, rating or outcome to filter.',
    'query_mix': 'Click a bar or legend item to filter.',
    'segment': 'Click a bar or legend item to filter.',
    'radar': 'Click a platform vertex or legend item to filter.',
    'gap': 'Click a cell to filter by language and device.',
    'rating_mix': 'Click a star rating or legend item to filter.',
    'trend': 'Click a month or legend item to filter.',
    'bubble': 'Click a bubble or legend item to filter.',
}


def _single_platform(state):
    return (state or {}).get('AI_Platform', {}).get('value')


def _panel_class(name, single_platform=None):
    base = 'panel panel-' + name
    if single_platform == 'DeepSeek':
        return base + ' highlight-ds'
    if single_platform == 'ChatGPT':
        return base + ' highlight-cg'
    return base


def _chart_hint(name, single_platform=None):
    if name in ('sankey', 'query_mix', 'segment'):
        return f'{single_platform} Highlighted' if (name == 'segment' and single_platform) else ''
    if name == 'radar':
        return f'{single_platform} Highlighted vs. Benchmark · Click to Filter' if single_platform else 'Relative Scores · 0–100 · Click to Filter'
    if name == 'gap':
        return f'{single_platform} Values · Click to Filter' if single_platform else 'DeepSeek − ChatGPT · Click to Filter'
    if single_platform and name in ('trend', 'rating_mix', 'region_counts', 'bubble'):
        return f'{single_platform} Highlighted · Click to Filter'
    return 'Click to Filter'


def panel(name, state, months, metric, seg, animation, globe_metric='share', sankey_pct=False):
    spec = chart_spec(name, filter_key(months, state), state or {}, metric, seg, 'on' in (animation or []),
                      globe_metric=globe_metric, sankey_pct=sankey_pct)
    single_p = _single_platform(state)
    note = NOTES.get(name, '')
    hint = html.Span(_chart_hint(name, single_p), id={'type': 'chart-hint', 'name': name}, className='chart-hint', title=note)
    if name == 'map':
        controls = html.Div([
            hint,
            html.Div([
                html.Button('Reset View', id='globe-reset', n_clicks=0, type='button', className='sankey-tool',
                            title='Reset globe rotation, zoom, and region selection', **{'aria-label': 'Reset globe view'}),
            ], className='sankey-tools', role='group', **{'aria-label': 'Globe view controls'}),
        ], className='chart-heading-right')
    else:
        controls = hint
    return html.Section([
        html.Div([
            html.H2(heading(name, metric, seg, single_p, globe_metric), id={'type': 'chart-title', 'name': name}, title=note),
            controls,
        ], className='chart-heading'),
        dcc.Store(id={'type': 'chart-signature', 'name': name}, data=json.dumps(spec, separators=(',', ':'))),
        html.Div(
            dcc.Graph(
                id={'type': 'chart', 'name': name},
                config=CONFIG,
                className='chart',
                style={'width': '100%'},
                figure=cross_chart(*spec),
                animate=False,
            ),
            className='chart-stage',
            id=f'{name}-stage',
        ),
    ], className=_panel_class(name, single_p), id={'type': 'chart-panel', 'name': name})


def heading(name, metric, seg, single_platform=None, globe_metric='share'):
    label = METRICS[metric]['label']
    if name == 'map':
        if globe_metric and globe_metric != 'share' and globe_metric in METRICS:
            gm_label = METRICS[globe_metric]['label']
            return f'{gm_label} by Region ({single_platform})' if single_platform else f'{gm_label} by Region'
        if single_platform:
            return f'{single_platform} Sessions by Region'
        return TITLES['map']
    if name == 'radar' and single_platform:
        return f'Performance Profile ({single_platform} Highlighted)'
    if name == 'segment':
        return f'{label} by {SEGMENTS[seg]}'
    if name == 'trend':
        return f'{label} by Month'
    if name == 'gap':
        return f'{label} by Language and Device ({single_platform})' if single_platform else f'{label} Gap by Language and Device'
    return TITLES[name]


def benchmark_panel(state=None, months=FULL):
    key = filter_key(months, state)
    single_p = _single_platform(state)
    no_plat_key = (key[0], key[1], tuple((c, v) for c, v in key[2] if c != 'AI_Platform'))
    frame = cross_frame(no_plat_key)
    return html.Section([
        html.Div([
            html.H2('Define Your Ideal AI Response', className='panel-h2'),
            html.Div([
                html.Button('Balanced', id='preset-balanced', n_clicks=0, type='button', className='sankey-tool',
                            title='Accuracy ≥ 80%, Speed ≤ 3.0s, Rating ≥ 4★'),
                html.Button('Speed First', id='preset-speed', n_clicks=0, type='button', className='sankey-tool',
                            title='Accuracy ≥ 75%, Speed ≤ 1.5s, Rating ≥ 4★'),
                html.Button('Zero-Defect', id='preset-strict', n_clicks=0, type='button', className='sankey-tool',
                            title='Accuracy ≥ 90%, Speed ≤ 2.5s, Rating = 5★, No Correction'),
            ], className='sankey-tools'),
        ], className='chart-heading'),
        html.Div([
            html.Div([
                html.Div([
                    html.Label('Minimum Accuracy (%)', htmlFor='bench-acc'),
                    html.Span('80%', id='bench-acc-val', className='bench-val-pill'),
                ], className='bench-row-header'),
                dcc.Slider(id='bench-acc', min=65, max=99, step=1, value=80,
                           allow_direct_input=False, updatemode='drag',
                           marks={65: '65%', 80: '80%', 99: '99%'},
                           tooltip={'always_visible': False}),
            ], className='bench-row'),
            html.Div([
                html.Div([
                    html.Label('Maximum Response Time', htmlFor='bench-speed'),
                    html.Span('3.0s', id='bench-speed-val', className='bench-val-pill'),
                ], className='bench-row-header'),
                dcc.Slider(id='bench-speed', min=0.5, max=5.5, step=0.1, value=3.0,
                           allow_direct_input=False, updatemode='drag',
                           marks={0.5: '0.5s', 3.0: '3.0s', 5.5: '5.5s'},
                           tooltip={'always_visible': False}),
            ], className='bench-row'),
            html.Div([
                html.Div([
                    html.Label('Minimum User Rating', htmlFor='bench-rating'),
                    html.Span('4★', id='bench-rating-val', className='bench-val-pill'),
                ], className='bench-row-header'),
                dcc.Slider(id='bench-rating', min=3, max=5, step=1, value=4,
                           allow_direct_input=False, updatemode='drag',
                           marks={3: '3★', 4: '4★', 5: '5★'},
                           tooltip={'always_visible': False}),
            ], className='bench-row'),
            html.Div([
                html.Div([
                    html.Label('Correction Requirement'),
                    html.Span('Optional', id='bench-nocorr-val', className='bench-val-pill'),
                ], className='bench-row-header'),
                dcc.Checklist(id='bench-nocorr', options=[{'label': ' No Correction Needed', 'value': 'on'}],
                              value=[], className='animation-toggle'),
            ], className='bench-row'),
        ], className='bench-controls'),
        html.Div(benchmark_results(frame, 80, 3.0, 4, False, active_platform=single_p), className='bench-results', id='benchmark-results'),
    ], className=_panel_class('benchmark', single_p), id='panel-benchmark')


def page_layout(page, state=None, months=FULL, metric='Accuracy_Pct', seg='Topic_Category', animation=('on',), globe_metric='share', sankey_pct=False):
    page = page if page in PAGES else 'overview'
    def plot(name):
        return panel(name, state, months, metric, seg, animation, globe_metric=globe_metric, sankey_pct=sankey_pct)
    if page == 'overview':
        return html.Div([plot('map'), plot('region_counts'), plot('bubble')], className='chapter-layout overview-layout')
    if page == 'prompts':
        return html.Div([plot('sankey'), plot('query_mix'), plot('segment')], className='chapter-layout prompts-layout')
    if page == 'performance':
        return html.Div([plot('radar'), plot('gap'), plot('trend')], className='chapter-layout performance-layout')
    return html.Div([plot('rating_mix'), benchmark_panel(state, months)], className='chapter-layout experience-layout')


def choices(id, value, options, aria_label=None):
    def _btn_content(o):
        if o.get('sub'):
            return [html.Span(o['label']), html.Span(o['sub'], className='choice-sub')]
        return o['label']
    return html.Div([dcc.Store(id=id, data=value), html.Div([
        html.Button(_btn_content(o), id={'type': id + '-button', 'name': o['value']},
                    n_clicks=0, type='button', className='choice-item' + (' is-selected' if o['value'] == value else ''),
                    **{'aria-pressed': 'true' if o['value'] == value else 'false'})
        for o in options], className='choice-list', role='group', **{'aria-label': aria_label or ('Measure' if id == 'metric-dd' else 'Group by')})])


def choose_option(trigger, ids, current):
    valid = [i['name'] for i in ids]
    value = trigger.get('name') if isinstance(trigger, dict) else current
    if value not in valid:
        value = current
    return value, ['choice-item' + (' is-selected' if x == value else '') for x in valid], ['true' if x == value else 'false' for x in valid]


@app.callback(Output('metric-dd', 'data'), Output({'type': 'metric-dd-button', 'name': ALL}, 'className'), Output({'type': 'metric-dd-button', 'name': ALL}, 'aria-pressed'),
              Input({'type': 'metric-dd-button', 'name': ALL}, 'n_clicks'), State({'type': 'metric-dd-button', 'name': ALL}, 'id'), State('metric-dd', 'data'), prevent_initial_call=True)
def choose_metric(clicks, ids, current):
    return choose_option(ctx.triggered_id, ids, current)


@app.callback(Output('segment-dd', 'data'), Output({'type': 'segment-dd-button', 'name': ALL}, 'className'), Output({'type': 'segment-dd-button', 'name': ALL}, 'aria-pressed'),
              Input({'type': 'segment-dd-button', 'name': ALL}, 'n_clicks'), State({'type': 'segment-dd-button', 'name': ALL}, 'id'), State('segment-dd', 'data'), prevent_initial_call=True)
def choose_segment(clicks, ids, current):
    return choose_option(ctx.triggered_id, ids, current)


@app.callback(Output('globe-metric', 'data'), Output({'type': 'globe-metric-button', 'name': ALL}, 'className'), Output({'type': 'globe-metric-button', 'name': ALL}, 'aria-pressed'),
              Input({'type': 'globe-metric-button', 'name': ALL}, 'n_clicks'), State({'type': 'globe-metric-button', 'name': ALL}, 'id'), State('globe-metric', 'data'), prevent_initial_call=True)
def choose_globe_metric(clicks, ids, current):
    return choose_option(ctx.triggered_id, ids, current)


@app.callback(Output({'type': 'chart', 'name': 'map'}, 'figure', allow_duplicate=True),
              Output({'type': 'chart-signature', 'name': 'map'}, 'data', allow_duplicate=True),
              Input('globe-reset', 'n_clicks'),
              State('click-store', 'data'), State('month-slider', 'value'), State('globe-metric', 'data'),
              prevent_initial_call=True)
def reset_globe_view(n_clicks, state, months, globe_metric):
    if not n_clicks:
        raise PreventUpdate
    clean_state = {k: v for k, v in (state or {}).items() if k != 'ISO3'}
    spec = chart_spec('map', filter_key(months, clean_state), clean_state, 'Accuracy_Pct', 'Topic_Category', False,
                      globe_metric=globe_metric or 'share')
    fig = cross_chart(*spec)
    fig.update_layout(uirevision=f"globe-reset-{n_clicks}")
    return fig, json.dumps(spec, separators=(',', ':'))


MONTH_MARKS = {i: month_label(MONTHS[i]) for i in (0, 6, 12, len(MONTHS) - 1)}

app.layout = html.Div([
    dcc.Store(id='click-store', data={}),
    html.Header(html.Div([
        html.Div([
            html.Span('ChatGPT', className='brand-title'),
            html.Span('vs.', className='brand-cross'),
            html.Span('DeepSeek', className='brand-title'),
        ], className='brand'),
        dcc.RadioItems(id='page-nav', value='overview', className='nav-list',
                       options=[{'label': html.Span(label, className='nav-text'), 'value': p} for p, (label, _) in PAGES.items()],
                       inputClassName='nav-input', labelClassName='nav-item'),
        html.Div([
            html.Button([html.Span(className='key-swatch key-cg'), 'ChatGPT'],
                        id={'type': 'header-platform-btn', 'name': 'ChatGPT'}, n_clicks=0, type='button',
                        className='key-item key-btn', title='Click to highlight & filter ChatGPT'),
            html.Button([html.Span(className='key-swatch key-ds'), 'DeepSeek'],
                        id={'type': 'header-platform-btn', 'name': 'DeepSeek'}, n_clicks=0, type='button',
                        className='key-item key-btn', title='Click to highlight & filter DeepSeek'),
        ], className='platform-key'),
    ], className='nav-inner'), className='site-header'),
    html.Main([
        html.Header([
            html.Div([html.Div('MIS480C • GROUP 7 COMPARATIVE ANALYSIS', className='eyebrow'),
                      html.H1(id='page-title', children=PAGES['overview'][1])]),
            html.Div([html.Span(id='sample-count', className='sample-count'),
                      html.Span(id='status', className='status')], className='hero-meta'),
        ], className='page-hero'),
        html.Div([
            html.Div(id='active-filters', className='active-filters'),
            html.Button('Reset Filters', id='reset', n_clicks=0, className='reset'),
        ], className='selection-bar'),
        html.Div([
            html.Div([html.Label('Region', htmlFor='region-picker'),
                      dcc.Dropdown(id='region-picker', options=REGION_OPTIONS, value=None,
                                   placeholder='All Regions', searchable=True, clearable=True, className='region-picker')],
                     className='ctl region-ctl'),
            html.Div([html.Label('AI Platform'),
                      choices('platform-dd', 'ALL',
                              [{'label': 'All', 'value': 'ALL'},
                               *[{'label': p, 'sub': PLATFORM_MODELS.get(p, ''), 'value': p} for p in PLATFORMS]],
                              aria_label='AI Platform')],
                     className='ctl platform-ctl'),
            html.Div([html.Label('Query Type'),
                      choices('query-dd', 'ALL',
                              [{'label': 'All', 'value': 'ALL'}, {'label': 'General', 'value': 'General'}, {'label': 'Technical', 'value': 'Technical'}],
                              aria_label='Query Type')],
                     id='query-control', className='ctl query-ctl', style={'display': 'none'}),
            html.Div([html.Label('Topic Category', htmlFor='topic-picker'),
                      dcc.Dropdown(id='topic-picker', options=TOPIC_OPTIONS, value=None,
                                   placeholder='All Topics', searchable=True, clearable=True, className='topic-picker')],
                     id='topic-control', className='ctl topic-ctl', style={'display': 'none'}),
            html.Div([html.Label('Globe Metric'),
                      choices('globe-metric', 'share', [
                          {'label': 'Platform Share', 'value': 'share'},
                          {'label': 'Accuracy', 'value': 'Accuracy_Pct'},
                          {'label': 'Speed', 'value': 'Response_Speed_sec'},
                          {'label': 'Correction Rate', 'value': 'Correction_Pct'},
                      ], aria_label='Globe Metric')],
                     id='globe-metric-control', className='ctl globe-metric-ctl', style={}),
            html.Div([html.Label('Animation'),
                      dcc.Checklist(id='animate-bubble', options=[{'label': ' Monthly', 'value': 'on'}],
                                    value=['on'], className='animation-toggle')],
                     id='animation-control', className='ctl animation-ctl', style={}),
            html.Div([html.Label('Measure'),
                      choices('metric-dd', 'Accuracy_Pct', [{'label': m['label'], 'value': k} for k, m in METRICS.items()])],
                     id='metric-control', className='ctl metric-ctl', style={'display': 'none'}),
            html.Div([html.Label('Group By'),
                      choices('segment-dd', 'Topic_Category', [{'label': v, 'value': k} for k, v in SEGMENTS.items()])],
                     id='segment-control', className='ctl segment-ctl', style={'display': 'none'}),
            html.Div([html.Label('Date Range'),
                      dcc.RangeSlider(id='month-slider', min=0, max=FULL[1], step=1, value=FULL,
                                      allowCross=False, allow_direct_input=False, updatemode='mouseup',
                                      marks=MONTH_MARKS,
                                      tooltip={'always_visible': False, 'transform': 'monthLabel'},
                                      className='month-range')],
                     className='ctl date-ctl'),
        ], className='controls-bar'),
        html.Div(id='kpis', className='kpis'),
        html.Div([
            html.Div(page_layout('overview'), id='tab-overview', style={'display': 'block'}),
            html.Div(page_layout('prompts'), id='tab-prompts', style={'display': 'none'}),
            html.Div(page_layout('performance'), id='tab-performance', style={'display': 'none'}),
            html.Div(page_layout('experience'), id='tab-experience', style={'display': 'none'}),
        ], id='page-content', className='page-content'),
        html.Footer('Source: DeepSeek vs. ChatGPT · Simulated Usage Sample · Jul 2023–Feb 2025', className='foot'),
    ], className='main'),
], className='shell')


@app.callback(
    Output('tab-overview', 'style'), Output('tab-prompts', 'style'),
    Output('tab-performance', 'style'), Output('tab-experience', 'style'),
    Output('page-title', 'children'),
    Output('metric-control', 'style'), Output('segment-control', 'style'), Output('animation-control', 'style'),
    Output('query-control', 'style'), Output('topic-control', 'style'), Output('globe-metric-control', 'style'),
    Input('page-nav', 'value'),
    prevent_initial_call=True,
)
def navigate(page):
    page = page if page in PAGES else 'overview'
    show_metric = {} if page == 'performance' else {'display': 'none'}
    show_segment = {'display': 'none'}
    show_anim = {} if page == 'overview' else {'display': 'none'}
    show_qt = {} if page in ('prompts', 'performance') else {'display': 'none'}
    show_gm = {} if page == 'overview' else {'display': 'none'}
    return (
        {'display': 'block'} if page == 'overview' else {'display': 'none'},
        {'display': 'block'} if page == 'prompts' else {'display': 'none'},
        {'display': 'block'} if page == 'performance' else {'display': 'none'},
        {'display': 'block'} if page == 'experience' else {'display': 'none'},
        PAGES[page][1],
        show_metric, show_segment, show_anim, show_qt, show_qt, show_gm,
    )


@app.callback(Output({'type': 'platform-dd-button', 'name': ALL}, 'className'),
              Output({'type': 'platform-dd-button', 'name': ALL}, 'aria-pressed'),
              Input('click-store', 'data'),
              State({'type': 'platform-dd-button', 'name': ALL}, 'id'), prevent_initial_call=True)
def sync_platform_buttons(state, ids):
    valid = [i['name'] for i in ids]
    value = (state or {}).get('AI_Platform', {}).get('value', 'ALL')
    if value not in valid:
        value = 'ALL'
    return ['choice-item' + (' is-selected' if x == value else '') for x in valid], ['true' if x == value else 'false' for x in valid]


@app.callback(Output({'type': 'header-platform-btn', 'name': ALL}, 'className'),
              Input('click-store', 'data'),
              State({'type': 'header-platform-btn', 'name': ALL}, 'id'), prevent_initial_call=True)
def sync_header_legend(state, ids):
    active = (state or {}).get('AI_Platform', {}).get('value')
    out = []
    for i in ids:
        p = i['name']
        if not active:
            out.append('key-item key-btn')
        elif active == p:
            out.append('key-item key-btn ' + ('is-selected-cg' if p == 'ChatGPT' else 'is-selected'))
        else:
            out.append('key-item key-btn is-dimmed')
    return out


@app.callback(Output({'type': 'query-dd-button', 'name': ALL}, 'className'),
              Output({'type': 'query-dd-button', 'name': ALL}, 'aria-pressed'),
              Input('click-store', 'data'),
              State({'type': 'query-dd-button', 'name': ALL}, 'id'), prevent_initial_call=True)
def sync_query_buttons(state, ids):
    valid = [i['name'] for i in ids]
    value = (state or {}).get('Query_Type', {}).get('value', 'ALL')
    if value not in valid:
        value = 'ALL'
    return ['choice-item' + (' is-selected' if x == value else '') for x in valid], ['true' if x == value else 'false' for x in valid]


@app.callback(Output('click-store', 'data'), Output('month-slider', 'value'), Output('region-picker', 'value'), Output('topic-picker', 'value'),
              Output({'type': 'chart', 'name': ALL}, 'clickData'),
              Output({'type': 'chart', 'name': ALL}, 'restyleData'),
              Input({'type': 'chart', 'name': ALL}, 'clickData'),
              Input({'type': 'chart', 'name': ALL}, 'restyleData'),
              Input({'type': 'remove-filter', 'col': ALL}, 'n_clicks'),
              Input({'type': 'platform-dd-button', 'name': ALL}, 'n_clicks'),
              Input({'type': 'header-platform-btn', 'name': ALL}, 'n_clicks'),
              Input({'type': 'query-dd-button', 'name': ALL}, 'n_clicks'),
              Input('reset', 'n_clicks'),
              Input('globe-reset', 'n_clicks'),
              Input('region-picker', 'value'),
              Input('topic-picker', 'value'),
              State({'type': 'chart', 'name': ALL}, 'id'), State('segment-dd', 'data'), State('click-store', 'data'), prevent_initial_call=True)
def select_from_chart(clicks, restyles, remove_clicks, platform_clicks, header_clicks, query_clicks, reset, globe_reset, region, topic, ids, seg, previous):
    trigger = ctx.triggered_id
    cleared_clicks = [None for _ in ids]
    cleared_restyles = [None for _ in ids]
    if trigger == 'reset':
        return {}, FULL, None, None, cleared_clicks, cleared_restyles
    if trigger == 'globe-reset':
        if not globe_reset:
            raise PreventUpdate
        state = {k: v.copy() for k, v in (previous or {}).items()}
        state.pop('ISO3', None)
        return state, no_update, None, no_update, cleared_clicks, cleared_restyles
    if isinstance(trigger, dict) and trigger.get('type') == 'header-platform-btn':
        if not any(header_clicks or []):
            raise PreventUpdate
        val = trigger.get('name')
        state = {k: v.copy() for k, v in (previous or {}).items()}
        if state.get('AI_Platform', {}).get('value') == val:
            state.pop('AI_Platform', None)
        elif val in FILTER_VALUES['AI_Platform']:
            state['AI_Platform'] = {'value': val, 'source': 'header-legend'}
        else:
            raise PreventUpdate
        return state, no_update, no_update, no_update, cleared_clicks, cleared_restyles
    if isinstance(trigger, dict) and trigger.get('type') == 'platform-dd-button':
        if not any(platform_clicks or []):
            raise PreventUpdate
        val = trigger.get('name')
        state = {k: v.copy() for k, v in (previous or {}).items()}
        if val == 'ALL':
            if 'AI_Platform' not in state:
                raise PreventUpdate
            state.pop('AI_Platform', None)
        elif val in FILTER_VALUES['AI_Platform']:
            if state.get('AI_Platform', {}).get('value') == val:
                state.pop('AI_Platform', None)
            else:
                state['AI_Platform'] = {'value': val, 'source': 'platform-dd'}
        else:
            raise PreventUpdate
        return state, no_update, no_update, no_update, cleared_clicks, cleared_restyles
    if isinstance(trigger, dict) and trigger.get('type') == 'query-dd-button':
        if not any(query_clicks or []):
            raise PreventUpdate
        val = trigger.get('name')
        state = {k: v.copy() for k, v in (previous or {}).items()}
        if val == 'ALL':
            if 'Query_Type' not in state:
                raise PreventUpdate
            state.pop('Query_Type', None)
        elif val in FILTER_VALUES['Query_Type']:
            if state.get('Query_Type', {}).get('value') == val:
                state.pop('Query_Type', None)
            else:
                state['Query_Type'] = {'value': val, 'source': 'query-dd'}
        else:
            raise PreventUpdate
        return state, no_update, no_update, no_update, cleared_clicks, cleared_restyles
    if isinstance(trigger, dict) and trigger.get('type') == 'remove-filter':
        if not any(remove_clicks or []):
            raise PreventUpdate
        col = trigger.get('col')
        if col == 'DateRange':
            return no_update, FULL, no_update, no_update, cleared_clicks, cleared_restyles
        state = {k: v.copy() for k, v in (previous or {}).items()}
        if col in state:
            state.pop(col, None)
            return state, no_update, (None if col == 'ISO3' else no_update), (None if col == 'Topic_Category' else no_update), cleared_clicks, cleared_restyles
        raise PreventUpdate
    if trigger == 'region-picker':
        state = {k: v.copy() for k, v in (previous or {}).items()}
        if region == state.get('ISO3', {}).get('value'):
            raise PreventUpdate
        if region is None:
            state.pop('ISO3', None)
        elif region in FILTER_VALUES['ISO3']:
            state['ISO3'] = {'value': region, 'source': 'region-picker'}
        else:
            raise PreventUpdate
        return state, no_update, no_update, no_update, cleared_clicks, cleared_restyles
    if trigger == 'topic-picker':
        state = {k: v.copy() for k, v in (previous or {}).items()}
        if topic == state.get('Topic_Category', {}).get('value'):
            raise PreventUpdate
        if topic is None:
            state.pop('Topic_Category', None)
        elif topic in FILTER_VALUES['Topic_Category']:
            state['Topic_Category'] = {'value': topic, 'source': 'topic-picker'}
        else:
            raise PreventUpdate
        return state, no_update, no_update, no_update, cleared_clicks, cleared_restyles
    if not isinstance(trigger, dict):
        raise PreventUpdate

    if ctx.triggered and ctx.triggered[0]['prop_id'].endswith('.restyleData'):
        for gid, rdata in zip(ids, restyles):
            if gid != trigger or not rdata or len(rdata) < 2:
                continue
            edits, trace_indices = rdata[0], rdata[1]
            if not isinstance(edits, dict) or 'visible' not in edits or not trace_indices:
                raise PreventUpdate
            idx = trace_indices[0]
            cname = gid['name']
            state = {k: v.copy() for k, v in (previous or {}).items()}
            if cname in PLATFORM_LEGEND_CHARTS and idx in (0, 1):
                val = PLATFORMS[idx]
                if state.get('AI_Platform', {}).get('value') == val:
                    state.pop('AI_Platform', None)
                else:
                    state['AI_Platform'] = {'value': val, 'source': f'{cname}-legend'}
                return state, no_update, no_update, no_update, cleared_clicks, cleared_restyles
            if cname == 'query_mix' and idx in (0, 1):
                val = ['General', 'Technical'][idx]
                if state.get('Query_Type', {}).get('value') == val:
                    state.pop('Query_Type', None)
                else:
                    state['Query_Type'] = {'value': val, 'source': 'query_mix-legend'}
                return state, no_update, no_update, no_update, cleared_clicks, cleared_restyles
        raise PreventUpdate

    for gid, data in zip(ids, clicks):
        if gid != trigger or not data or not data.get('points'):
            continue
        result = click_selection(gid['name'], data['points'][0], seg)
        if not result:
            raise PreventUpdate
        state = {k: v.copy() for k, v in (previous or {}).items()}
        same = all(state.get(k, {}).get('value') == v for k, v in result.items())
        for k, v in result.items():
            if same:
                state.pop(k, None)
            else:
                state[k] = {'value': v, 'source': gid['name']}
        if state == (previous or {}):
            raise PreventUpdate
        return (state, no_update,
                state.get('ISO3', {}).get('value') if 'ISO3' in result else no_update,
                state.get('Topic_Category', {}).get('value') if 'Topic_Category' in result else no_update,
                cleared_clicks, cleared_restyles)
    raise PreventUpdate


@app.callback(Output('kpis', 'children'), Output('sample-count', 'children'), Output('status', 'children'),
              Output('active-filters', 'children'),
              Input('click-store', 'data'), Input('month-slider', 'value'), Input('page-nav', 'value'))
def update_kpis(state, months, page):
    key = filter_key(months, state)
    frame = cross_frame(key)
    lo, hi, filters = key
    start_lbl, end_lbl = month_label(MONTHS[lo]), month_label(MONTHS[hi])
    date = f'{start_lbl} to {end_lbl}'
    badges = []
    if (lo, hi) != tuple(FULL):
        badges.append(html.Span([
            f'Date: {start_lbl} – {end_lbl}',
            html.Button('×', id={'type': 'remove-filter', 'col': 'DateRange'}, n_clicks=0, type='button',
                        className='filter-chip-remove', title='Reset date range', **{'aria-label': 'Reset date range'})
        ], className='filter-chip'))
    for col, val in filters:
        if col == 'Month':
            display = month_label(val)
        elif col == 'ISO3':
            display = REGION_NAMES.get(val, val)
        elif col == 'User_Rating':
            display = f'{val} Stars'
        elif col == 'Correction_Needed':
            display = 'Needed a Correction' if val == 1 else 'No Correction Recorded'
        else:
            display = str(val)
        badges.append(html.Span([
            f'{FILTER_LABELS[col]}: {display}',
            html.Button('×', id={'type': 'remove-filter', 'col': col}, n_clicks=0, type='button',
                        className='filter-chip-remove', title=f'Remove {FILTER_LABELS[col]} filter',
                        **{'aria-label': f'Remove {FILTER_LABELS[col]} filter'})
        ], className='filter-chip'))
    if not badges:
        badges = [html.Span('All Sessions', className='filter-neutral')]
    region_filtered = 'ISO3' in dict(filters)
    return kpi_block(frame, page, region_filtered=region_filtered), f'{len(frame):,} Sessions', date, badges


@app.callback(Output('bench-acc', 'value'), Output('bench-speed', 'value'),
              Output('bench-rating', 'value'), Output('bench-nocorr', 'value'),
              Input('preset-balanced', 'n_clicks'), Input('preset-speed', 'n_clicks'), Input('preset-strict', 'n_clicks'),
              prevent_initial_call=True)
def apply_benchmark_preset(b_bal, b_spd, b_str):
    tid = ctx.triggered_id
    if tid == 'preset-balanced':
        return 80, 3.0, 4, []
    if tid == 'preset-speed':
        return 75, 1.5, 4, []
    if tid == 'preset-strict':
        return 90, 2.5, 5, ['on']
    raise PreventUpdate


@app.callback(Output('benchmark-results', 'children'),
              Output('bench-acc-val', 'children'), Output('bench-speed-val', 'children'),
              Output('bench-rating-val', 'children'), Output('bench-nocorr-val', 'children'),
              Output('panel-benchmark', 'className'),
              Input('click-store', 'data'), Input('month-slider', 'value'),
              Input('bench-acc', 'value'), Input('bench-speed', 'value'),
              Input('bench-rating', 'value'), Input('bench-nocorr', 'value'))
def update_benchmark(state, months, min_acc, max_speed, min_rating, no_corr):
    key = filter_key(months, state)
    single_p = _single_platform(state)
    no_plat_key = (key[0], key[1], tuple((c, v) for c, v in key[2] if c != 'AI_Platform'))
    frame = cross_frame(no_plat_key)
    acc = 80 if min_acc is None else min_acc
    spd = 3.0 if max_speed is None else max_speed
    rat = 4 if min_rating is None else min_rating
    noc = 'on' in (no_corr or [])
    return (
        benchmark_results(frame, acc, spd, rat, noc, active_platform=single_p),
        f"{int(acc)}%",
        f"{spd:.1f}s",
        f"{int(rat)}★",
        "Required" if noc else "Optional",
        _panel_class('benchmark', single_p),
    )


@app.callback(Output({'type': 'chart', 'name': MATCH}, 'figure'), Output({'type': 'chart-title', 'name': MATCH}, 'children'),
              Output({'type': 'chart-hint', 'name': MATCH}, 'children'), Output({'type': 'chart-signature', 'name': MATCH}, 'data'),
              Output({'type': 'chart-panel', 'name': MATCH}, 'className'),
              Input('click-store', 'data'), Input('month-slider', 'value'), Input('metric-dd', 'data'), Input('segment-dd', 'data'), Input('animate-bubble', 'value'),
              Input('globe-metric', 'data'),
              State({'type': 'chart', 'name': MATCH}, 'id'), State({'type': 'chart-signature', 'name': MATCH}, 'data'))
def update_chart(state, months, metric, seg, animation, globe_metric, gid, previous):
    name = gid['name']
    spec = chart_spec(name, filter_key(months, state), state or {}, metric, seg, 'on' in (animation or []),
                      globe_metric=globe_metric or 'share')
    signature = json.dumps(spec, separators=(',', ':'))
    single_p = _single_platform(state)
    panel_cls = _panel_class(name, single_p)
    is_legend_action = any(
        isinstance(v, dict) and str(v.get('source', '')).endswith('-legend')
        for v in (state or {}).values()
    )
    if signature == previous and not is_legend_action and name != 'query_mix':
        return no_update, no_update, no_update, no_update, panel_cls
    fig = cross_chart(*spec)
    if is_legend_action:
        fig.update_layout(uirevision=f"{name}-{single_p or 'all'}-{len(state or {})}")
    return fig, heading(name, metric, seg, single_p, globe_metric=globe_metric or 'share'), _chart_hint(name, single_p), signature, panel_cls


if __name__ == '__main__':
    app.run(jupyter_mode='external', debug=False, port=int(os.environ.get('PORT', '8050')))


