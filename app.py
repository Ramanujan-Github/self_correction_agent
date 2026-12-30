"""
app.py: Streamlit UI for the Self-Correction Agent (version 1 + clean-data guard).

Run with:   streamlit run app.py

Turn "Clean-data guard" off in the sidebar to get version 1 exactly.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import agent_core as ac

st.set_page_config(page_title="Self-Correction Agent", page_icon="🧹",
                   layout="wide")

# Colours used across every chart, so the app reads as one system
INK, MUTED = "#1f2937", "#6b7280"
GOOD, BAD, ACCENT = "#0f766e", "#b45309", "#4338ca"

st.markdown("""
<style>
  .block-container {padding-top: 3.5rem; max-width: 1200px;}
  h1 {font-weight: 700; letter-spacing: -0.02em;}
  .stage {font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase;
          color: #6b7280; margin-bottom: -0.6rem;}
  [data-testid="stMetricValue"] {font-size: 1.8rem;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Cached data loading and pipeline runs
# ---------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_california():
    from data import load_california as _load
    return _load()


@st.cache_data(show_spinner=False)
def run_benchmark(df, target, missing_rate, outlier_rate, params):
    """Damage clean data on purpose, repair it, and grade the repair."""
    features = [c for c in df.select_dtypes("number").columns if c != target]
    dirty, mask = ac.inject_errors(df[features + ([target] if target else [])],
                                   missing_rate, outlier_rate,
                                   exclude=(target,) if target else ())
    result = ac.run_pipeline(dirty[features], **params)
    evaluation = None if result["skipped"] else ac.evaluate(
        result, dirty, df, mask, features)
    return dirty, mask, features, result, evaluation


@st.cache_data(show_spinner=False)
def run_clean_test(X, params):
    """Run on clean data with and without the guard. Ideal: 0 values changed."""
    v1 = ac.run_pipeline(X, **{**params, "guard": False})
    guarded = ac.run_pipeline(X, **{**params, "guard": True})
    return (ac.count_changes(X, v1["cleaned"]), guarded,
            ac.count_changes(X, guarded["cleaned"]))


@st.cache_data(show_spinner=False)
def run_upload(X, params):
    return ac.run_pipeline(X, **params)


def demo_frame(n_rows):
    df = load_california()
    if n_rows < len(df):
        df = df.sample(n_rows, random_state=ac.SEED).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------
def confusion_heatmap(cm, title):
    labels = [["True negative", "False positive"],
              ["False negative", "True positive"]]
    total = cm.sum()
    text = [[f"<b>{cm[i][j]:,}</b><br>{labels[i][j]}<br>"
             f"{cm[i][j] / total:.1%}" for j in range(2)] for i in range(2)]
    # Colour by row share so the small 'outlier' row is still readable
    row_share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig = go.Figure(go.Heatmap(
        z=row_share, x=["Kept as normal", "Flagged as outlier"],
        y=["Actually normal", "Actually outlier"],
        text=text, texttemplate="%{text}", textfont={"size": 13},
        colorscale=[[0, "#f8fafc"], [1, ACCENT]], showscale=False,
        hovertemplate="%{y} → %{x}<extra></extra>"))
    fig.update_layout(title=title, height=360, margin=dict(l=10, r=10, t=50, b=10),
                      yaxis=dict(autorange="reversed"),
                      font=dict(color=INK))
    return fig


def nrmse_bars(table):
    mean_row = table.loc["MEAN"].sort_values()
    colours = [GOOD if "agent" in n.lower() else "#cbd5e1" for n in mean_row.index]
    fig = go.Figure(go.Bar(
        x=mean_row.values, y=mean_row.index, orientation="h",
        marker_color=colours, text=[f"{v:.3f}" for v in mean_row.values],
        textposition="outside"))
    fig.add_vline(x=1.0, line_dash="dot", line_color=MUTED,
                  annotation_text="= guessing the average",
                  annotation_position="top")
    fig.update_layout(height=320, margin=dict(l=10, r=40, t=30, b=10),
                      xaxis_title="Mean NRMSE (lower is better)",
                      yaxis=dict(autorange="reversed"), font=dict(color=INK))
    return fig


def strategy_chips(chosen, profile):
    rows = []
    for col, s in chosen.items():
        first = profile.loc[col, "queue"][0]
        rows.append({"Column": col, "Profile's first guess": first,
                     "Agent kept": s,
                     "Overridden?": "Yes" if s != first else ""})
    return pd.DataFrame(rows)


def colour_decisions(log):
    def style(v):
        if isinstance(v, str) and v.startswith("ACCEPT"):
            return f"color: {GOOD}; font-weight: 600"
        if isinstance(v, str) and v.startswith("ROLLBACK"):
            return f"color: {BAD}; font-weight: 600"
        return ""
    return log.style.map(style, subset=["decision"])


# ---------------------------------------------------------------------
# Clean-data guard panels
# ---------------------------------------------------------------------
def show_health(result):
    """The guard's verdict: clean / blanks only / damaged."""
    h = result.get("health")
    if not h:
        st.caption("Clean-data guard is off: version 1 behaviour "
                   "(always detects and erases with fixed contamination).")
        return
    st.markdown('<p class="stage">Clean-data guard</p>', unsafe_allow_html=True)
    st.subheader("Does this data need cleaning?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Blank cells", f"{h['blanks']:,}")
    c2.metric("Impossible values", f"{h['impossible']:,}",
              help="Opposite sign to the rest of the column and far from the "
                   "median, e.g. a negative population.")
    c3.metric("Placeholder codes", f"{h['codes']:,}",
              help="Extreme values like 9999 or -999 that repeat.")
    c4.metric("Flags after verification", f"{h['flagged_verified']:,}",
              f"{h['flagged_verified'] - h['flagged_v1']:+,} vs version 1",
              delta_color="inverse")
    {"clean": st.success, "blanks_only": st.info,
     "damaged": st.warning}[h["mode"]](h["verdict"])


def review_table(result, X, limit=200):
    """Unusual-but-possible values: listed for a human, never changed silently."""
    review, rz = result["review"], result["residual_z"]
    rows = []
    for col in review.columns:
        for idx in review.index[review[col].to_numpy()]:
            rows.append({"row": idx, "column": col, "value": X.at[idx, col],
                         "how far from what its row predicts (z)":
                             None if pd.isna(rz.at[idx, col]) else round(rz.at[idx, col], 1)})
    if not rows:
        st.caption("No unusual values to review.")
        return
    tbl = pd.DataFrame(rows).sort_values(
        "how far from what its row predicts (z)", ascending=False, na_position="first")
    st.markdown(f"**{len(tbl):,} unusual values for review** (not changed). "
                "These are extreme but possible, so the agent won't erase them "
                "without evidence. Check the top of the list by hand.")
    st.dataframe(tbl.head(limit), hide_index=True, width="stretch", height=300)


def show_agent_tabs(result, X):
    """Tabs shared by demo and upload mode (stages 2-5)."""
    profile, chosen, log = result["profile"], result["chosen"], result["decision_log"]

    t_prof, t_det, t_self = st.tabs(["Profile", "Detection", "Self-correction"])

    with t_prof:
        st.caption("Bowley skew decides each column's starting queue: "
                   "skewed columns try median first, symmetric ones mean first.")
        show = profile.copy()
        show["queue"] = show["queue"].apply(lambda q: " → ".join(q))
        st.dataframe(show, width="stretch")

    with t_det:
        cell_flag, row_flag = result["cell_flag"], result["row_flag"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows flagged by Isolation Forest", f"{row_flag.sum():,}",
                  f"{row_flag.mean():.0%} of rows", delta_color="off")
        c2.metric("Cells flagged as outliers", f"{int(cell_flag.values.sum()):,}")
        c3.metric("Cells to impute", f"{int(result['to_impute'].isna().values.sum()):,}")
        per_col = cell_flag.sum().rename("flagged cells").to_frame()
        st.bar_chart(per_col, color=ACCENT, height=260)

        flagged_rows = cell_flag.any(axis=1)
        if flagged_rows.any():
            st.markdown("**Sample of flagged values** (highlighted cells were erased and refilled)")
            sample_idx = flagged_rows[flagged_rows].index[:15]
            flags = cell_flag.loc[sample_idx]
            st.dataframe(X.loc[sample_idx].style.apply(
                lambda _: np.where(flags, f"background-color: {BAD}33", ""), axis=None
            ).format(precision=3), width="stretch")

    with t_self:
        st.caption("The agent hides 5% of known values, tests every strategy on them, "
                   "and keeps one only if it is plausible and at least 2% better.")
        timing = result["timings"]
        cols = st.columns(len(timing))
        for c, (s, t) in zip(cols, timing.items()):
            c.metric(f"{s} self-test", f"{t:.1f}s")

        st.markdown("**What the agent kept per column**")
        st.dataframe(strategy_chips(chosen, profile), hide_index=True,
                     width="stretch")

        st.markdown("**Decision log**")
        col_pick = st.selectbox("Column", ["All columns"] + list(profile.index))
        view = log if col_pick == "All columns" else log[log["column"] == col_pick]
        st.dataframe(colour_decisions(view), hide_index=True,
                     width="stretch", height=380)

        n_roll = log["decision"].str.startswith("ROLLBACK").sum()
        n_over = sum(chosen[c] != profile.loc[c, "queue"][0] for c in chosen)
        st.info(f"{n_roll} rollbacks in total. The self-test overrode the "
                f"profile's first guess on {n_over} of {len(chosen)} columns.")


def show_evaluation(dirty, mask, features, result, ev, key):
    """KPIs + Data and Evaluation tabs (needs an answer key)."""
    has_out = (mask[features] == "outlier").values.any()
    has_miss = (mask[features] == "missing").values.any()
    agent, med = "Self-correction agent", "Detect + median everywhere"
    det, miss, e2e = ev["detection"], ev["missing_only"], ev["end_to_end"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Errors injected", f"{int((mask[features] != '').values.sum()):,}")
    k2.metric("Detection precision",
              f"{det.loc['ALL', 'precision']:.0%}" if has_out else "n/a")
    k3.metric("Detection recall",
              f"{det.loc['ALL', 'recall']:.0%}" if has_out else "n/a")
    if has_miss:
        gain = 1 - miss.loc["MEAN", agent] / miss.loc["MEAN", med]
        k4.metric("Imputation NRMSE",
                  f"{miss.loc['MEAN', agent]:.3f}", f"{gain:.0%} lower than median",
                  delta_color="normal" if gain >= 0 else "inverse")

    t_data, t_eval = st.tabs(["Data", "Evaluation"])
    with t_data:
        st.markdown("**Injected errors per column**")
        counts = mask[features].apply(lambda c: c.value_counts()).T.fillna(0)
        counts = counts.drop(columns="", errors="ignore").astype(int)
        if counts.shape[1]:
            st.bar_chart(counts, color=["#94a3b8", BAD][:counts.shape[1]], height=260)
        st.markdown("**First rows of the damaged data**")
        st.dataframe(dirty.head(12).round(3), width="stretch")

    with t_eval:
        st.subheader("Confusion matrix: outlier detection")
        if not has_out:
            st.caption("No outliers were injected, so there is nothing to detect. "
                       "Every flag would be a false positive.")
        st.caption("Every observed cell is one prediction. Cells injected as "
                   "missing are excluded, because detection had no value to judge.")
        c_pick, c_flags = st.columns(2)
        pick = c_pick.selectbox("Show for", ["All columns"] + features,
                                key=f"cm_col_{key}")
        flag_sets = {"Final flags (what the agent erased)": result["cell_flag"]}
        if result.get("health"):
            flag_sets["Version 1 flags (before the guard)"] = result["v1_flag"]
        which = c_flags.radio("Flags", list(flag_sets), horizontal=True,
                              key=f"cm_flags_{key}")
        cm = ac.detection_confusion(flag_sets[which], mask,
                                    None if pick == "All columns" else pick)
        left, right = st.columns([3, 2])
        left.plotly_chart(confusion_heatmap(cm, pick), width="stretch",
                          key=f"cm_fig_{key}")
        tn, fp, fn, tp = cm.ravel()
        with right:
            st.markdown("#### Reading it")
            st.markdown(
                f"- **{tp:,} true positives**: real outliers caught\n"
                f"- **{fp:,} false positives**: normal values wrongly erased\n"
                f"- **{fn:,} false negatives**: outliers that slipped through\n"
                f"- **{tn:,} true negatives**: normal values left alone\n\n"
                f"Precision = TP / (TP + FP) = **{tp / max(tp + fp, 1):.1%}**  \n"
                f"Recall = TP / (TP + FN) = **{tp / max(tp + fn, 1):.1%}**")
        st.dataframe(ac.detection_report(flag_sets[which], mask), width="stretch")

        if has_miss:
            st.subheader("Imputation quality")
            st.caption("NRMSE on cells that were injected as missing. "
                       "1.0 means as good as guessing the column average.")
            st.plotly_chart(nrmse_bars(miss), width="stretch", key=f"nrmse_{key}")
        with st.expander("Per-column tables"):
            if has_miss:
                st.markdown("**Missing cells only**")
                st.dataframe(miss, width="stretch")
            st.markdown("**All damaged cells (end to end)**")
            st.dataframe(e2e, width="stretch")


def show_clean_test(changed_v1, guarded, changed_guard, X):
    show_health(guarded)
    st.divider()
    st.subheader("Clean-data test: did the agent leave good data alone?")
    st.caption("Nothing was injected, so every value the agent changes is a mistake. "
               "The right answer is 0.")
    a, b = st.columns(2)
    a.metric("Good values changed by version 1", f"{changed_v1:,}")
    b.metric("Good values changed with the guard", f"{changed_guard:,}",
             f"{changed_guard - changed_v1:+,}", delta_color="inverse")
    if changed_guard == 0:
        st.success("The agent recognised the data as clean and changed nothing.")
    review_table(guarded, X)


# ---------------------------------------------------------------------
# Sidebar: settings
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Demo: California Housing", "Clean my own CSV"],
                    help="Demo damages clean data so it can be graded. "
                         "Your own CSV runs the agent only (no answer key).")

    guard = st.toggle("Clean-data guard", value=True,
                      help="On: verify every flag and leave clean data untouched. "
                           "Off: version 1 exactly.")
    with st.expander("Detection", expanded=False):
        contamination = st.slider("Isolation Forest contamination", 0.01, 0.40, 0.15, 0.01)
        z_cell = st.slider("Robust z inside flagged rows", 2.0, 6.0, 3.5, 0.5)
        z_hard = st.slider("Robust z flagged anywhere", 5.0, 15.0, 8.0, 0.5)
        verify_z = st.slider("Verification: keep flag if row disagrees by z >",
                             3.0, 20.0, 8.0, 1.0, disabled=not guard)
    with st.expander("Self-correction", expanded=False):
        skew_threshold = st.slider("Skew threshold", 0.02, 0.5, 0.1, 0.02)
        holdout_frac = st.slider("Self-test holdout", 0.02, 0.20, 0.05, 0.01)
        min_gain = st.slider("Minimum gain to switch", 0.0, 0.10, 0.02, 0.01)
        max_oor = st.slider("Max implausible guesses", 0.0, 0.05, 0.01, 0.005)

params = dict(contamination=contamination, z_cell=z_cell, z_hard=z_hard,
              skew_threshold=skew_threshold, holdout_frac=holdout_frac,
              min_gain=min_gain, max_out_of_range=max_oor,
              guard=guard, verify_z=verify_z)

st.markdown('<p class="stage">Automated data cleaning</p>', unsafe_allow_html=True)
st.title("Self-Correction Agent")
st.write("Detects anomalies, tests four imputation strategies on itself, "
         "and rolls back any choice that isn't plausible or clearly better. "
         "The clean-data guard makes sure it doesn't damage data that was fine.")


# ---------------------------------------------------------------------
# Demo mode
# ---------------------------------------------------------------------
if mode.startswith("Demo"):
    with st.sidebar:
        st.divider()
        st.subheader("Demo data")
        n_rows = st.slider("Rows to use", 2000, 20640, 10000, 1000,
                           help="Fewer rows run faster (KNN is the slow step).")
        inject = st.toggle("Inject errors", value=True,
                           help="Off = clean-data test: the right answer is to "
                                "change nothing.")
        missing_rate = st.slider("Missing values injected", 0.0, 0.20, 0.05, 0.01,
                                 disabled=not inject)
        outlier_rate = st.slider("Outliers injected", 0.0, 0.10, 0.02, 0.005,
                                 disabled=not inject)

    if st.button("Run the agent", type="primary"):
        st.session_state.demo_ready = True

    if not st.session_state.get("demo_ready"):
        st.info("Click **Run the agent** to start. The confusion matrix appears "
                "in the Evaluation tab after the run. Turn **Inject errors** off "
                "to test the agent on clean data.")
        st.stop()

    try:
        df = demo_frame(n_rows)
    except Exception as e:  # usually no internet for the dataset download
        st.error(f"Couldn't load California Housing ({e}). "
                 "Check your internet connection, or switch to 'Clean my own CSV'.")
        st.stop()
    features = [c for c in df.columns if c != "MedHouseVal"]

    if not inject or (missing_rate == 0 and outlier_rate == 0):
        with st.spinner("Running the agent on clean data, with and without the guard…"):
            changed_v1, guarded, changed_guard = run_clean_test(df[features], params)
        show_clean_test(changed_v1, guarded, changed_guard, df[features])
        st.stop()

    with st.spinner("Damaging the data, then letting the agent repair it…"):
        dirty, mask, features, result, ev = run_benchmark(
            df, "MedHouseVal", missing_rate, outlier_rate, params)

    show_health(result)
    if result["skipped"]:
        st.warning("The guard judged the damaged data as clean, so nothing was "
                   "changed or graded. This happens when injected outliers look "
                   "possible and there are no blanks; see the review list.")
        review_table(result, dirty[features])
        st.stop()
    st.divider()
    show_evaluation(dirty, mask, features, result, ev, key="demo")

    st.divider()
    st.subheader("Inside the agent")
    show_agent_tabs(result, dirty[features])

    cleaned = result["cleaned"].copy()
    cleaned["MedHouseVal"] = dirty["MedHouseVal"]
    st.download_button("Download cleaned data (CSV)",
                       cleaned.to_csv(index=False).encode(),
                       "cleaned_california_housing.csv", "text/csv")


# ---------------------------------------------------------------------
# Upload mode
# ---------------------------------------------------------------------
else:
    up = st.file_uploader("Upload a CSV", type="csv")
    if up is None:
        st.caption("The agent works on numeric columns. Common blank markers "
                   "like ?, N/A and - are treated as missing.")
        st.stop()

    raw = pd.read_csv(up, na_values=["?", "N/A", "NA", "n/a", "-", "", "null"])
    numeric = raw.select_dtypes("number").columns.tolist()
    if len(numeric) < 2:
        st.error("Need at least two numeric columns.")
        st.stop()

    target = st.selectbox("Target column to leave untouched (optional)",
                          ["(none)"] + numeric)
    features = [c for c in numeric if c != target]
    skipped = [c for c in raw.columns if c not in numeric]
    if skipped:
        st.caption(f"Skipped non-numeric columns: {', '.join(skipped)}")

    X = raw[features].astype(float)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(X):,}")
    c2.metric("Numeric columns cleaned", len(features))
    c3.metric("Missing cells", f"{int(X.isna().values.sum()):,}")

    if st.button("Run the agent", type="primary"):
        st.session_state.upload_ready = True
        st.session_state.force_clean = False
    if not st.session_state.get("upload_ready"):
        st.stop()

    force = st.session_state.get("force_clean", False)
    with st.spinner("Running the agent…"):
        result = run_upload(X, {**params, "force_clean": force})

    show_health(result)

    if result["skipped"]:
        # ---- the data is clean: change nothing, offer review + benchmark ----
        review_table(result, X)
        if st.button("Clean it anyway (erase the reviewed values)"):
            st.session_state.force_clean = True
            st.rerun()
        st.download_button("Download your data (unchanged)",
                           raw.to_csv(index=False).encode(), "unchanged.csv",
                           "text/csv")

        st.divider()
        st.markdown('<p class="stage">Clean data is useful</p>', unsafe_allow_html=True)
        st.subheader("Benchmark the agent on your clean data")
        st.write("Clean data is the only kind with an answer key. The agent "
                 "damages a copy on purpose, repairs it, and is graded with a "
                 "confusion matrix. Your file is not changed.")
        b1, b2 = st.columns(2)
        b_miss = b1.slider("Missing values to inject", 0.0, 0.20, 0.05, 0.01, key="bm")
        b_out = b2.slider("Outliers to inject", 0.0, 0.10, 0.02, 0.005, key="bo")
        if st.button("Run benchmark", type="primary"):
            st.session_state.bench_ready = True
        if st.session_state.get("bench_ready") and (b_miss or b_out):
            data = raw[numeric].astype(float)
            tgt = None if target == "(none)" else target
            with st.spinner("Damaging a copy, then grading the repair…"):
                b_dirty, b_mask, b_feat, b_res, b_ev = run_benchmark(
                    data, tgt, b_miss, b_out, params)
            show_health(b_res)
            if b_res["skipped"]:
                st.warning("The guard judged the damaged copy as clean. "
                           "Inject some blanks or more outliers.")
            else:
                show_evaluation(b_dirty, b_mask, b_feat, b_res, b_ev, key="bench")
        st.stop()

    if result["health"] and result["health"]["mode"] == "blanks_only":
        review_table(result, X)

    st.success("Done. There is no answer key for your data, so the self-test "
               "scores in the decision log are the accuracy evidence.")
    show_agent_tabs(result, X)

    out = raw.copy()
    out[features] = result["cleaned"]
    st.download_button("Download cleaned CSV", out.to_csv(index=False).encode(),
                       "cleaned.csv", "text/csv")
