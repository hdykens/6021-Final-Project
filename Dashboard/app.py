### CLAUDE CODE WROTE ESSENTIALLY ALL OF THIS CODE! We originally started exploring streamlit more manually,
### but after Prince's lecture on using Claude for dashboards, we let Claude take over to see its capabilities

## NOTE: TO RUN DASHBOARD IN BROWSER, ACTIVATE IT FROM THE TERMINAL (DON'T RUN WITH PYTHON ARROW)
### steps to run dashboard: pip install -r Dashboard/requirements.txt (once)
### python -m streamlit run Dashboard\app.py

import base64
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gaussian_kde

import models
import precompute


def style_table(dataframe):
    return dataframe.style.set_properties(
        **{
            "background-color": "#FFFFFF",
            "color": "#253247",
            "border-color": "#E2E8F0",
        }
    ).set_table_styles(
        [
            {
                "selector": "th",
                "props": [
                    ("background-color", "#EAF0F7"),
                    ("color", "#253247"),
                    ("font-weight", "bold"),
                ],
            }
        ]
    )


def highlight_missing(row):
    if row["Missing Values"] > 0:
        return ["background-color: #FCE8E6; color: #253247"] * len(row)
    else:
        return ["background-color: #FFFFFF; color: #253247"] * len(row)


# ==================================================
# PAGE SETUP
# ==================================================

st.set_page_config(
    page_title="DS 6021: Screen Time and Sleep (UVA Data Science M.S.)",
    page_icon=str(Path(__file__).resolve().parent / "assets" / "moon_no_stars.png"),
    layout="wide"
)

# ==========================================
# COURSE HEADER
# ==========================================

header_html = (
    '<div style="font-family: Georgia, serif; margin-bottom: 12px;">'

    # First row: Course information
    '<div style="color: #83B9E8; font-size: 13px; font-weight: 600;">'
    'DS 6021 / Introduction to Predictive Modeling'
    '</div>'

    # Second row: University (left) and group members (right)
    '<div style="display: flex; justify-content: space-between; '
    'align-items: baseline; flex-wrap: wrap; gap: 8px; '
    'margin-top: 4px; margin-bottom: 4px;">'

    '<div style="color: #D5DEEA; font-size: 12px;">'
    'University of Virginia · MS in Data Science'
    '</div>'

    '<div style="color: #AEBED2; font-size: 11px; text-align: right;">'
    'Jacob Ellis · Maddie Smith · Jack Brennan · '
    'Anna Phillips · Hannah Dykens'
    '</div>'

    '</div>'

    # Divider directly below
    '<div style="border-bottom: 1px solid #425470;"></div>'

    '</div>'
)

st.markdown(header_html, unsafe_allow_html=True)

# Title and subtitle on the left, UVA Data Science logo on the right
title_col, logo_col = st.columns([6, 1], vertical_alignment="center")

with title_col:

    # Moon image inline with the title text (embedded so it always loads)
    moon_b64 = base64.b64encode(
        (Path(__file__).resolve().parent / "assets" / "moon_no_stars.png").read_bytes()
    ).decode()
    st.markdown(
        f'# <img src="data:image/png;base64,{moon_b64}" alt="" '
        'style="height: 0.95em; vertical-align: -0.12em; margin-right: 0.2em;">'
        "Screen Time & Sleep",
        unsafe_allow_html=True
    )

    st.write(
        "Can we predict how well you'll sleep? Exploring relationships "
        "between digital habits and sleep outcomes using synthetic health data."
    )

with logo_col:

    st.image(
        str(Path(__file__).resolve().parent / "assets" / "uva_data_science_logo_white.png"),
        width="stretch"
    )


# ==================================================
# LOAD DATA
# ==================================================

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "01_Kaggle_Cleaning_EDA"
    / "sleep_doomscrolling_habits.csv"
)


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

df = load_data(DATA_PATH)

# Cleaned data used by the model notebooks (and the model tabs)
CLEAN_PATH = (
    Path(__file__).resolve().parent.parent
    / "01_Kaggle_Cleaning_EDA"
    / "sleep_clean.csv"
)


@st.cache_resource(show_spinner=False)
def load_saved_results():
    """Model results saved by precompute.py, or None.

    The file is only used if it was made from the current models.py and
    data; otherwise the app trains the models itself.
    """
    if not precompute.RESULTS_PATH.exists():
        return None
    try:
        with open(precompute.RESULTS_PATH, "rb") as f:
            payload = pickle.load(f)
    except Exception:
        return None
    if payload.get("fingerprint") != precompute.fingerprint():
        return None
    return payload["results"]


# Use the saved results when available; otherwise train once and cache
@st.cache_resource(show_spinner=False)
def get_knn_results(path):
    saved = load_saved_results()
    if saved is not None:
        return saved["knn"]
    return models.run_knn(pd.read_csv(path))


@st.cache_resource(show_spinner=False)
def get_clustering_results(path):
    saved = load_saved_results()
    if saved is not None:
        return saved["clustering"]
    return models.run_clustering(pd.read_csv(path))


@st.cache_resource(show_spinner=False)
def get_linear_results(path):
    saved = load_saved_results()
    if saved is not None:
        return saved["linear"]
    return models.run_linear(pd.read_csv(path))


def adjusted_r2(lin):
    """Train and test adjusted R² for the plain and Lasso linear models.

    Same formula as 03_Lasso_Regularization/Sleep_LR_V1_lasso.ipynb:
    1 - (1 - R²)(n - 1) / (n - k - 1), with n = all observations and
    k = predictors in the model (all of them, or the ones Lasso kept).
    """
    n = lin["n_train"] + lin["n_test"]
    out = []
    for key, k in [("ols", lin["ols"]["n_features"]), ("lasso", lin["lasso"]["n_kept"])]:
        out.append({
            split: 1 - (1 - lin[key][split]["r2"]) * (n - 1) / (n - k - 1)
            for split in ["train", "test"]
        })
    return out


@st.cache_resource(show_spinner=False)
def get_logistic_results(path):
    saved = load_saved_results()
    if saved is not None:
        return saved["logistic"]
    return models.run_logistic(pd.read_csv(path))


# Sleep quality groups for the logistic tab, ordered worst to best
LOGIT_GROUP_COLORS = {"Poor": "#CC6677", "Good": "#DDCC77", "Best": "#44AA99"}


MODEL_NAMES = {"OvR": "One-vs-Rest (OvR)", "Multinomial": "Multinomial"}


def render_logistic(res, key, outcome_label, show_unregularized=True):
    """One outcome of the logistic regression tabs.

    With show_unregularized, a switch compares the model with and without
    Lasso; otherwise only the Lasso model is shown.
    """

    if show_unregularized:
        version = st.segmented_control(
            "Model Version",
            ["No Regularization", "Lasso Regularization"],
            default="No Regularization",
            key=f"{key}_version"
        ) or "No Regularization"
    else:
        version = "Lasso Regularization"

    is_lasso = version == "Lasso Regularization"
    m = res["lasso"] if is_lasso else res["unreg"]
    test, base = m["test"], m["baseline_test"]

    # Which candidate won (OvR vs. multinomial) and why
    chosen = m["chosen"]
    other = "Multinomial" if chosen == "OvR" else "OvR"
    val_loss = m["comparison"].set_index("model")["log_loss"]
    if m["select_by"] == "cv":
        if val_loss[chosen] < val_loss[other]:
            note = "it also had the lower validation log loss"
        else:
            note = "even though its validation log loss was slightly higher"
        reason = (
            f"based on 5-fold cross-validated log loss ({note}: "
            f"{val_loss[chosen]:.4f} vs. {val_loss[other]:.4f})"
        )
    else:
        reason = (
            f"because it had the lower validation log loss "
            f"({val_loss[chosen]:.4f} vs. {val_loss[other]:.4f})"
        )
    st.success(
        f"**Selected model: {MODEL_NAMES[chosen]}"
        + (" with Lasso" if is_lasso else "")
        + f"**, chosen over {MODEL_NAMES[other]} {reason}."
    )

    # ------------------------------------------
    # HEADLINE NUMBERS
    # ------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Test Accuracy",
        f"{test['accuracy']:.0%}",
        delta=f"{test['accuracy'] - base['accuracy']:+.1%} vs. baseline",
        help=(
            f"Baseline = always guessing the most common group "
            f"({base['accuracy']:.0%} accurate)."
        ),
        border=True
    )
    c2.metric(
        "Macro F1",
        f"{test['macro_f1']:.2f}",
        delta=f"{test['macro_f1'] - base['macro_f1']:+.2f} vs. baseline",
        help=(
            "Average F1 score across groups, so small groups count as much "
            "as large ones. More informative than accuracy when the groups "
            "are unbalanced."
        ),
        border=True
    )
    c3.metric(
        "Test Log Loss",
        f"{test['log_loss']:.3f}",
        delta=f"{test['log_loss'] - base['log_loss']:+.3f} vs. baseline",
        delta_color="inverse",
        help="How well the predicted probabilities fit. Lower is better.",
        border=True
    )
    c4.metric(
        "Predictors Used",
        f"{m['n_used']} of {m['n_features']}",
        help=(
            f"{m['chosen']} model"
            + (f", penalty C = {m['C']:.3g} (smaller C = stronger penalty)."
               if is_lasso else ".")
        ),
        border=True
    )

    # ------------------------------------------
    # CONFUSION MATRIX  |  RECALL BY GROUP
    # ------------------------------------------

    cm_left, cm_right = st.columns(2, gap="medium")

    with cm_left:

        st.subheader("Where the Model Gets Confused")

        fig_cm = px.imshow(
            m["confusion"],
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual", color="People"),
            title=f"Confusion Matrix (Test Set, n = {int(m['confusion'].to_numpy().sum())})"
        )
        fig_cm.update_traces(textfont_size=14)
        fig_cm.update_layout(**CHART_LAYOUT, height=420)

        st.plotly_chart(fig_cm, width="stretch", theme=None)

    with cm_right:

        st.subheader("How Often Each Group Is Identified")

        recall = m["recall"].rename("recall").reset_index()
        recall.columns = ["group", "recall"]
        recall["color"] = [
            LOGIT_GROUP_COLORS.get(g.split(" ")[0], "#4477AA") for g in recall["group"]
        ]

        fig_rec = go.Figure(go.Bar(
            x=recall["recall"],
            y=recall["group"],
            orientation="h",
            marker_color=recall["color"],
            text=recall["recall"].map("{:.0%}".format),
            textposition="outside"
        ))
        fig_rec.update_yaxes(autorange="reversed")
        fig_rec.update_xaxes(tickformat=".0%", range=[0, 1.1])
        fig_rec.update_layout(
            **CHART_LAYOUT,
            height=420,
            title="Recall by Group (share correctly identified)",
            xaxis_title="Recall"
        )

        st.plotly_chart(fig_rec, width="stretch", theme=None)

    # ------------------------------------------
    # COEFFICIENTS  |  MODEL CHOICE
    # ------------------------------------------

    coef_left, coef_right = st.columns([3, 2], gap="medium")

    with coef_left:

        st.subheader("Strongest Predictors")

        coefs = m["coefs"]
        used = coefs[(coefs != 0).any(axis=1)]
        ranked = used.abs().max(axis=1).sort_values(ascending=False).index

        # Lasso: show every predictor it kept. No regularization keeps all
        # of them, so show only the 12 largest.
        if is_lasso:
            top = used.loc[ranked]
            coef_title = f"All {len(top)} Predictors Lasso Kept (log-odds)"
        else:
            top = used.loc[ranked[:12]]
            coef_title = "Largest Coefficients by Group (log-odds)"
        limit = float(np.abs(top.to_numpy()).max()) if len(top) else 1.0

        # Grow the chart so every row stays readable; the chart beside it
        # uses the same height so the two line up
        coef_height = max(480, 30 * len(top) + 150)

        fig_coef = px.imshow(
            top,
            text_auto=".2f",
            color_continuous_scale="RdBu",
            zmin=-limit,
            zmax=limit,
            aspect="auto",
            labels=dict(x="", y="", color="Coefficient"),
            title=coef_title
        )
        fig_coef.update_layout(**CHART_LAYOUT, height=coef_height)

        st.plotly_chart(fig_coef, width="stretch", theme=None)
        st.caption(
            "Blue means the predictor makes that group more likely, red less "
            "likely. Numeric predictors are standardized, so coefficients are "
            "per one standard deviation."
            + (" Zeros were removed by Lasso." if is_lasso else "")
        )

    with coef_right:

        if is_lasso:

            st.subheader("Choosing the Penalty")

            cv = m["cv_curve"].sort_values("C")

            fig_cv = go.Figure()
            fig_cv.add_trace(go.Scatter(
                x=np.concatenate([cv["C"], cv["C"][::-1]]),
                y=np.concatenate([cv["log_loss"] + cv["std"],
                                  (cv["log_loss"] - cv["std"])[::-1]]),
                fill="toself",
                fillcolor="rgba(68, 119, 170, 0.15)",
                line=dict(width=0),
                hoverinfo="skip",
                name="±1 SD across folds"
            ))
            fig_cv.add_trace(go.Scatter(
                x=cv["C"],
                y=cv["log_loss"],
                mode="lines+markers",
                marker=dict(size=5),
                line=dict(color="#4477AA", width=2.5),
                name="Mean CV log loss"
            ))
            fig_cv.add_vline(
                x=m["C"],
                line_dash="dash",
                line_color="#EE8866",
                annotation_text=f"Chosen C = {m['C']:.3g}",
                annotation_position="top right"
            )
            fig_cv.update_xaxes(type="log", title="C (smaller = stronger penalty)")
            fig_cv.update_layout(
                **CHART_LAYOUT,
                height=coef_height,
                title=f"Cross-Validated Log Loss ({m['chosen']})",
                yaxis_title="CV Log Loss",
                legend=dict(orientation="h", y=-0.2)
            )

            st.plotly_chart(fig_cv, width="stretch", theme=None)

        else:

            st.subheader("Choosing the Model")

            comp = m["comparison"]
            colors = [
                "#94A3B8" if name == "Baseline"
                else "#4477AA" if name == m["chosen"]
                else "#CBD5E1"
                for name in comp["model"]
            ]

            fig_comp = go.Figure(go.Bar(
                x=comp["model"],
                y=comp["log_loss"],
                marker_color=colors,
                text=comp["log_loss"].map("{:.3f}".format),
                textposition="outside"
            ))
            fig_comp.update_layout(
                **CHART_LAYOUT,
                height=coef_height,
                title="Validation Log Loss",
                yaxis_title="Log Loss",
                yaxis_range=[0, comp["log_loss"].max() * 1.15]
            )

            st.plotly_chart(fig_comp, width="stretch", theme=None)

        st.caption(
            "One-vs-rest (OvR) fits a separate yes/no model for each group; "
            "multinomial fits all groups at once."
        )

    # ------------------------------------------
    # GROUP SIZES  |  TAKEAWAY
    # ------------------------------------------

    size_left, size_right = st.columns([3, 2], gap="medium")

    with size_left:

        st.subheader("How the Groups Are Split")

        counts = res["class_counts"].rename("people").reset_index()
        counts.columns = ["group", "people"]

        fig_counts = go.Figure(go.Bar(
            x=counts["group"],
            y=counts["people"],
            marker_color=[
                LOGIT_GROUP_COLORS.get(g.split(" ")[0], "#4477AA") for g in counts["group"]
            ],
            text=counts["people"],
            textposition="outside"
        ))
        fig_counts.update_layout(
            **CHART_LAYOUT,
            height=320,
            title="Number of People in Each Group",
            yaxis_title="People",
            yaxis_range=[0, counts["people"].max() * 1.15]
        )

        st.plotly_chart(fig_counts, width="stretch", theme=None)

    with size_right:

        st.subheader("Takeaway")

        top_feature = used.abs().max(axis=1).idxmax() if len(used) else None
        top_group = used.loc[top_feature].abs().idxmax() if top_feature else None
        top_sign = "more" if top_feature and used.loc[top_feature, top_group] > 0 else "less"
        most_common = res["class_counts"].idxmax()

        text = (
            f"The model is right **{test['accuracy']:.0%}** of the time, "
            f"compared with **{base['accuracy']:.0%}** for always guessing "
            f"**{most_common}**. Macro F1, which weighs every group equally, "
            f"is only {test['macro_f1']:.2f}, so the model struggles to pick "
            f"out the less common groups."
        )
        if top_feature == "Bedtime Screen Time Minutes":
            text += (
                f" **{top_feature}** has the largest effect: more screen time "
                f"makes **{top_group}** {top_sign} likely."
            )
        elif top_feature and ": " in top_feature:
            # Yes/no category: describe the people in it, not "more of it"
            people = {
                "Occupation Status: Employed Part-time": "part-time workers",
            }.get(top_feature, f"people in the {top_feature.split(': ')[1]} group")
            text += (
                f" **{top_feature}** has the largest effect: {people} are "
                f"{top_sign} likely to be in **{top_group}**."
            )
        elif top_feature:
            more_of = {
                "Sleep Latency Minutes": "taking longer to fall asleep",
            }.get(top_feature, "higher values")
            text += (
                f" **{top_feature}** has the largest effect: {more_of} makes "
                f"**{top_group}** {top_sign} likely."
            )
        st.info(text)

        if not is_lasso:
            st.caption(
                "Without regularization, the largest coefficients often "
                "belong to small categories and are likely noise. Switch to "
                "the Lasso version to see which predictors hold up."
            )

        if is_lasso:
            kept = used.index.tolist()
            st.caption(
                f"Lasso keeps {m['n_used']} of {m['n_features']} predictors"
                + (f": {', '.join(kept)}." if len(kept) <= 10 else ".")
            )


@st.cache_resource(show_spinner=False)
def get_bootstrap_results(path):
    saved = load_saved_results()
    if saved is not None:
        return saved["bootstrap"]
    return models.run_cluster_bootstrap(
        get_clustering_results(path), pd.read_csv(path)
    )


@st.cache_resource
def get_model_status():
    """Shared flag: once every model is trained and cached, skip the
    progress bar so it doesn't flash on later page loads."""
    return {"ready": False}


# ==================================================
# DOOMSCROLLER BOOTSTRAP (EDA TAB)
# ==================================================
# Same method and seed as 01_Kaggle_Cleaning_EDA/sleep_explore.ipynb,
# so the six numeric outcomes reproduce the notebook's results. Lives in
# app.py (not models.py) so it doesn't invalidate model_results.pkl.

DOOM_OUTCOMES = {
    "sleep_hours_per_night": "Sleep Duration (hours)",
    "sleep_latency_minutes": "Sleep Latency (minutes)",
    "sleep_quality_score": "Sleep Quality Score",
    "daytime_fatigue_score": "Daytime Fatigue Score",
    "number_of_night_wakeups": "Night Wakeups",
    "weekly_sleep_debt_hours": "Weekly Sleep Debt (hours)",
}

DOOM_COLORS = {
    "Higher for doomscrollers": "#4477AA",
    "Higher for non-doomscrollers": "#EE8866",
    "Not significant": "#94A3B8",
}


@st.cache_data(show_spinner=False)
def doomscroll_bootstrap(path, n_boot=5000, seed=123):
    """Bootstrap the difference in means, doomscrollers minus non-doomscrollers."""
    raw = pd.read_csv(path)

    rng = np.random.default_rng(seed)
    rows, boots = [], {}

    for outcome in DOOM_OUTCOMES:
        doom = raw.loc[raw["doomscroller"] == "Yes", outcome].dropna().to_numpy()
        non = raw.loc[raw["doomscroller"] == "No", outcome].dropna().to_numpy()

        # Same draw order as the notebook, so its numbers match exactly
        diffs = np.empty(n_boot)
        for b in range(n_boot):
            diffs[b] = (rng.choice(doom, size=len(doom), replace=True).mean()
                        - rng.choice(non, size=len(non), replace=True).mean())

        # Cohen's d: difference in pooled standard deviations
        pooled_sd = np.sqrt(((len(doom) - 1) * doom.var(ddof=1)
                             + (len(non) - 1) * non.var(ddof=1))
                            / (len(doom) + len(non) - 2))
        diff = doom.mean() - non.mean()

        rows.append({
            "variable": outcome,
            "label": DOOM_OUTCOMES[outcome],
            "mean_doom": doom.mean(),
            "mean_non": non.mean(),
            "n_doom": len(doom),
            "n_non": len(non),
            "diff": diff,
            "d": diff / pooled_sd,
        })
        boots[outcome] = diffs

    return pd.DataFrame(rows), pd.DataFrame(boots)


def effect_label(d):
    """Conventional Cohen's d size labels."""
    size = abs(d)
    if size < 0.2:
        return "negligible"
    if size < 0.5:
        return "small"
    if size < 0.8:
        return "medium"
    return "large"


def plain_difference(variable, diff, mean_non):
    """The difference in everyday units."""
    if variable == "sleep_hours_per_night":
        return f"{diff * 60:+.0f} min of sleep per night"
    if variable == "sleep_latency_minutes":
        return f"{diff:+.1f} min to fall asleep ({diff / mean_non:+.0%})"
    if variable == "weekly_sleep_debt_hours":
        return f"{diff:+.1f} hrs of sleep debt per week"
    if variable == "number_of_night_wakeups":
        return f"{diff:+.2f} wakeups per night"
    return f"{diff:+.2f} points"



# Variables measured as 0/1, shown as percentages in the bootstrap comparison
SHARE_VARS = set(models.BINARIES) | {"poor_sleep", "best_sleep"}

RESULT_COLORS = {
    "Higher in Cluster 2": "#4477AA",
    "Higher in Cluster 1": "#EE8866",
    "Not significant": "#94A3B8",
}


def fmt_value(value, variable):
    """Format a mean or difference: percentage points for 0/1 variables."""
    if variable in SHARE_VARS:
        return f"{value * 100:.1f}%"
    return f"{value:.2f}"


def forest_chart(rows, title, height):
    """Dot-and-whisker plot of standardized differences with their CIs."""
    rows = rows.sort_values("std_diff")
    fig = go.Figure()

    for result, color in RESULT_COLORS.items():
        part = rows[rows["result"] == result]
        if part.empty:
            continue
        hover = [
            f"<b>{r.label}</b><br>"
            f"Cluster 1: {fmt_value(r.mean_1, r.variable)}<br>"
            f"Cluster 2: {fmt_value(r.mean_2, r.variable)}<br>"
            f"Difference: {fmt_value(r.diff, r.variable)}<br>"
            f"CI: {fmt_value(r.lo, r.variable)} to {fmt_value(r.hi, r.variable)}"
            for r in part.itertuples()
        ]
        fig.add_trace(go.Scatter(
            x=part["std_diff"],
            y=part["label"],
            mode="markers",
            name=result,
            marker=dict(color=color, size=11),
            error_x=dict(
                type="data",
                symmetric=False,
                array=part["std_hi"] - part["std_diff"],
                arrayminus=part["std_diff"] - part["std_lo"],
                color=color,
                thickness=2.5,
                width=0
            ),
            hovertext=hover,
            hoverinfo="text"
        ))

    fig.add_vline(x=0, line_color="#253247", line_width=1)
    fig.update_yaxes(categoryorder="array", categoryarray=rows["label"].tolist())
    fig.update_layout(
        **{k: v for k, v in CHART_LAYOUT.items() if k != "margin"},
        height=height,
        title=title,
        xaxis_title="Difference (standard deviations)",
        margin=dict(l=40, r=20, t=90, b=40),
        legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom")
    )
    return fig


# Shared look for the model tab charts
CHART_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="white",
    font_color="#253247",
    margin=dict(l=40, r=20, t=60, b=40),
)


# Cluster 2 is the doomscrolling group, so it gets the same
# blue as doomscrollers in the EDA tab
CLUSTER_COLORS = {1: "#EE8866", 2: "#4477AA"}

# Coefficient colors for the regression tabs
SIGN_COLORS = {"More sleep": "#4477AA", "Less sleep": "#EE8866"}

COEF_NOTE = (
    "Numeric predictors are standardized, so their coefficients are the "
    "change in sleep hours per one standard deviation. Yes/no and "
    "category predictors are compared with a reference group."
)


def predicted_vs_actual_chart(pred):
    """Scatter of predicted vs. actual sleep hours, with a perfect-fit line."""
    fig = px.scatter(
        pred,
        x="actual",
        y="predicted",
        opacity=0.5,
        labels={"actual": "Actual Sleep (hours)",
                "predicted": "Predicted Sleep (hours)"},
        title="Predicted vs. Actual Sleep Hours (Test Set)"
    )
    fig.update_traces(marker_color="#4477AA")
    lo = min(pred["actual"].min(), pred["predicted"].min())
    hi = max(pred["actual"].max(), pred["predicted"].max())
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi],
        mode="lines",
        line=dict(color="#EE8866", dash="dash"),
        name="Perfect prediction"
    ))
    fig.update_layout(**CHART_LAYOUT, height=420,
                      legend=dict(orientation="h", y=-0.2))
    return fig


def residual_chart(pred):
    """Residuals (actual minus predicted) against predicted values."""
    resid = pred.assign(residual=pred["actual"] - pred["predicted"])
    fig = px.scatter(
        resid,
        x="predicted",
        y="residual",
        opacity=0.5,
        labels={"predicted": "Predicted Sleep (hours)",
                "residual": "Residual (actual − predicted)"},
        title="Residuals vs. Predicted (Test Set)"
    )
    fig.update_traces(marker_color="#4477AA")
    fig.add_hline(y=0, line_dash="dash", line_color="#EE8866")
    fig.update_layout(**CHART_LAYOUT, height=420)
    return fig


def coefficient_chart(coefs, title, n=10):
    """Horizontal bars of the n largest coefficients, colored by sign."""
    top = coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index)
    top = top.head(n).iloc[::-1].copy()
    top["effect"] = np.where(top["coef"] > 0, "More sleep", "Less sleep")

    fig = px.bar(
        top,
        x="coef",
        y="feature",
        orientation="h",
        color="effect",
        color_discrete_map=SIGN_COLORS,
        labels={"coef": "Change in Sleep Hours", "feature": "", "effect": ""},
        title=title
    )
    fig.update_yaxes(categoryorder="array", categoryarray=top["feature"].tolist())
    fig.update_layout(**CHART_LAYOUT, height=420,
                      legend=dict(orientation="h", y=-0.2))
    return fig


# ==================================================
# CREATE TABS
# ==================================================

# Holds the model-training progress bar (filled in after the EDA tab)
loading_slot = st.empty()

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "Dataset Overview and EDA",
        "Model 1: Linear Regression",
        "Model 2: Logistic Regression (Binned Sleep Hours)",
        "Model 3: Logistic Regression (Binned Sleep Scores)",
        "Model 4: KNN",
        "Model 5: Hierarchical Clustering",
        "Conclusions",
    ]
)



# ==================================================
# TAB 1: DATASET OVERVIEW AND EDA
# ==================================================

with tab1:

    # The group dropped sleep_quality_category from every model, so the
    # EDA page leaves it out of its tables and plot options too
    eda_df = df.drop(columns=["sleep_quality_category"])


    st.header("Dataset Overview")

    # Dataset intro and why it's synthetic, each paragraph with its
    # citation in a "?" tooltip
    st.markdown(
        "This [Kaggle dataset](https://www.kaggle.com/datasets/harpartapsingh13/sleep-and-doomscrolling-habits-dataset/data) contains synthetic observations related "
        "to screen-time habits, doomscrolling, and sleep patterns. *Why "
        "synthetic data?* Health-related data is heavily regulated due to "
        "patient privacy laws. Artificially-generated health data has "
        "therefore become a necessary and viable alternative (Gonzales et "
        "al., 2023).",
        help=(
            "**Citation:** Gonzales, A., Guruswamy, G., & Smith, S. R. (2023). "
            "Synthetic data in health care: A narrative review. *PLOS Digital "
            "Health*, 2(1), e0000082. "
            "https://doi.org/10.1371/journal.pdig.0000082"
        )
    )
    st.markdown(
        "Synthetic data generation usually falls into two categories: "
        "data-driven models (trained on real, individual observations) or "
        "knowledge-based simulators (built on clinical guidelines and "
        "population-level statistics, with no real patients) (Rujas et al., "
        "2025). **This Kaggle dataset was generated using the latter approach, "
        "using probability distributions to reflect general, publicly-known "
        "health trends.** Because these relationships were built into the data "
        "by its creator, the patterns in this dashboard should be read as "
        "associations that reflect those design choices, not as causal "
        "effects or evidence about real people.",
        help=(
            "**Citation:** Rujas, M., Martín Gómez del Moral Herranz, R., Fico, "
            "G., & Merino-Barbancho, B. (2025). Synthetic Data Generation in "
            "Healthcare: A scoping review of reviews on domains, motivations, "
            "and future applications. *International Journal of Medical "
            "Informatics*, 195, 105763. "
            "https://doi.org/10.1016/j.ijmedinf.2024.105763"
        )
    )

    # ------------------------------------------
    # HEADLINE NUMBERS
    # ------------------------------------------

    o1, o2, o3, o4 = st.columns(4)

    # Raw → after preprocessing, with the reason in the "?" tooltip
    n_obs_clean = int(df["sleep_quality_score"].notna().sum())
    o1.metric(
        "Observations",
        f"{len(df):,} → {n_obs_clean:,}",
        help=(
            f"{len(df) - n_obs_clean} observations were dropped during "
            "preprocessing due to missing `sleep_quality_score`"
        ),
        border=True
    )
    o2.metric("Variables", len(df.columns), border=True)
    o3.metric(
        "Missing Values",
        f"{eda_df.isna().sum().sum():,}",
        help=(
            "Missing numeric values (caffeine and exercise) were imputed "
            "with each variable's median before modeling. Missing categories "
            "were labeled \"Unknown,\" and the 40 rows missing "
            "`sleep_quality_score` were dropped."
        ),
        border=True
    )
    o4.metric(
        "Doomscrollers",
        f"{(df['doomscroller'] == 'Yes').mean():.0%}",
        help=(
            "Share of respondents classified as doomscrollers. This yes/no "
            "label comes with the dataset; it was not assigned afterward "
            "based on patterns in the screen-time data."
        ),
        border=True
    )

    # ------------------------------------------
    # KEY VARIABLES
    # ------------------------------------------

    num_col, cat_col = st.columns(2, gap="medium")

    with num_col:

        st.subheader("Key Numerical Variables")

        # One bullet per block so Sleep Latency can have its own "?" tooltip;
        # no gap between them so they still read as one list
        with st.container(gap=None):
            st.markdown("- **Bedtime Screen Time:** `bedtime_screen_time_minutes`")
            st.markdown("- **Sleep Duration:** `sleep_hours_per_night`")
            st.markdown(
                "- **Sleep Latency:** `sleep_latency_minutes`",
                help="The time it takes to transition from being fully awake to asleep."
            )
            st.markdown("- **Sleep Quality Score:** `sleep_quality_score`")

    with cat_col:

        st.subheader("Key Categorical Variables")

        st.markdown("- **Doomscroller Status:** `doomscroller`")

    # ------------------------------------------
    # DATASET PREVIEW  |  MISSING VALUES
    # ------------------------------------------

    preview_col, missing_col = st.columns(2, gap="medium")

    with preview_col:

        st.subheader("Dataset Preview")

        st.dataframe(
            style_table(eda_df.head(10)).format(precision=2),  # floats to 2 decimals
            width="stretch",
            height=320,
            hide_index=True
        )

    with missing_col:

        st.subheader("Missing Values by Variable")

        missing = pd.DataFrame({
            "Variable": eda_df.columns,
            "Missing Values": eda_df.isna().sum().values,
            "Percent Missing": (
                eda_df.isna().mean().values * 100
            ).round(2)
        })

        # Sort from most to least missing
        missing = missing.sort_values(
            "Missing Values",
            ascending=False
        )

        # Highlight rows with missing values
        styled_missing = missing.style.apply(
            highlight_missing,
            axis=1
        )

        st.dataframe(
            styled_missing,
            width="stretch",
            height=320,
            hide_index=True,
            column_config={
                "Percent Missing": st.column_config.NumberColumn(
                    "Percent Missing",
                    format="%.2f%%"
                )
            }
        )

    category_counts = df["sleep_quality_category"].value_counts()

    st.info(
        "**Preprocessing Note**: Missing numerical values were imputed using "
        "the median of each variable. Median imputation was selected "
        "to reduce the influence of extreme values and skewed distributions. "
        "We also dropped `sleep_quality_category`: its three groups were "
        "oddly even ("
        + ", ".join(f"{n} {g}" for g, n in category_counts.items())
        + ") and didn't match the heavily skewed sleep quality scores, so we "
        "use only the numerical `sleep_quality_score`."
    )

    # ==========================================
    # EXPLORATORY DATA ANALYSIS
    # ==========================================

    st.divider()
    st.header("Exploratory Data Analysis")

    st.write(
        "Explore relationships between screen-time habits "
        "and sleep outcomes using the visualizations below."
    )

    # Prepare data
    numeric_vars = df.select_dtypes(
        include="number"
    ).columns.drop(
        "respondent_id",
        errors="ignore"
    ).tolist()

    plot_df = df.copy()

    plot_df["doomscroller"] = (
        plot_df["doomscroller"].astype(str)
    )

    group_colors = {
        "Yes": "#4477AA",
        "No": "#EE8866"
    }

    # ------------------------------------------
    # SCATTERPLOT  |  DISTRIBUTIONS
    # ------------------------------------------

    top_left, top_right = st.columns(2, gap="medium")

    with top_left:

        st.subheader("Screen Time vs. Sleep Outcomes")

        scatter_options = {
            "Screen Time vs. Sleep Duration":
                "sleep_hours_per_night",
            "Screen Time vs. Sleep Latency":
                "sleep_latency_minutes"
        }

        selected_scatter = st.selectbox(
            "Choose a Relationship",
            list(scatter_options.keys())
        )

        y_var = scatter_options[selected_scatter]

        fig_scatter = px.scatter(
            plot_df,
            x="bedtime_screen_time_minutes",
            y=y_var,
            color="doomscroller",
            color_discrete_map=group_colors,
            category_orders={"doomscroller": ["Yes", "No"]},
            opacity=0.4,
            trendline="ols",
            title=selected_scatter,
            labels={
                "bedtime_screen_time_minutes":
                    "Bedtime Screen Time (minutes)",
                "sleep_hours_per_night":
                    "Sleep Duration (hours)",
                "sleep_latency_minutes":
                    "Sleep Latency (minutes)",
                "doomscroller": "Doomscroller"
            }
        )

        fig_scatter.update_layout(**CHART_LAYOUT, height=420)

        st.plotly_chart(fig_scatter, width="stretch", theme=None)

    with top_right:

        st.subheader("Variable Distributions")

        distribution_options = {
            "Bedtime Screen Time": "bedtime_screen_time_minutes",
            "Sleep Duration": "sleep_hours_per_night",
            "Sleep Latency": "sleep_latency_minutes",
            "Sleep Quality Score": "sleep_quality_score",
            "Doomscroller Status": "doomscroller"
        }

        selected_distribution = st.selectbox(
            "Choose a Variable",
            list(distribution_options.keys())
        )

        selected_var = distribution_options[selected_distribution]

        # Doomscroller status is categorical: one colored bar per group
        if selected_var == "doomscroller":

            fig_hist = px.histogram(
                plot_df,
                x=selected_var,
                color=selected_var,
                color_discrete_map=group_colors,
                category_orders={selected_var: ["Yes", "No"]},
                title=f"Distribution of {selected_distribution}",
                labels={selected_var: selected_distribution}
            )
            fig_hist.update_layout(showlegend=False)

        # Numerical variables
        else:

            fig_hist = px.histogram(
                df,
                x=selected_var,
                nbins=30,
                title=f"Distribution of {selected_distribution}",
                labels={selected_var: selected_distribution}
            )
            fig_hist.update_traces(
                marker_color="#4477AA",
                marker_line_color="white",
                marker_line_width=1
            )

        fig_hist.update_layout(
            **CHART_LAYOUT,
            height=420,
            yaxis_title="Number of Respondents"
        )

        # Sleep quality scores are whole numbers, so label whole numbers only
        if selected_var == "sleep_quality_score":
            fig_hist.update_xaxes(dtick=1)

        st.plotly_chart(fig_hist, width="stretch", theme=None)

    # ------------------------------------------
    # CORRELATION HEATMAP  |  KDE PLOT
    # ------------------------------------------

    bottom_left, bottom_right = st.columns(2, gap="medium")

    with bottom_left:

        st.subheader("Correlation Heatmap")

        heatmap_view = st.selectbox(
            "Choose Variables",
            ["All Numeric Variables", "Top 10 Correlates of Sleep Quality"]
        )

        # Calculate correlations using all numeric variables
        corr = df[numeric_vars].corr()

        if heatmap_view == "Top 10 Correlates of Sleep Quality":

            # Find the 10 variables most strongly correlated
            # with sleep_quality_score (excluding itself)
            top10 = (
                corr["sleep_quality_score"]
                .drop("sleep_quality_score")
                .abs()
                .sort_values(ascending=False)
                .head(10)
                .index
                .tolist()
            )

            # Include sleep quality score as the reference variable
            selected_vars = ["sleep_quality_score"] + top10

            corr_display = corr.loc[selected_vars, selected_vars]

        else:

            corr_display = corr

        fig_corr = px.imshow(
            corr_display,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            labels=dict(color="Correlation"),
            title=heatmap_view
        )

        fig_corr.update_layout(
            **CHART_LAYOUT,
            height=500,
            xaxis=dict(tickfont=dict(size=9)),
            yaxis=dict(tickfont=dict(size=9))
        )

        st.plotly_chart(fig_corr, width="stretch", theme=None)

    with bottom_right:

        st.subheader("Sleep Outcomes by Doomscroller Status")

        kde_options = {
            "Sleep Latency (minutes)": "sleep_latency_minutes",
            "Sleep Duration (hours)": "sleep_hours_per_night"
        }

        selected_kde = st.selectbox(
            "Choose a Sleep Outcome",
            list(kde_options.keys())
        )

        kde_var = kde_options[selected_kde]

        fig_kde = go.Figure()

        for group in ["Yes", "No"]:

            values = (
                plot_df.loc[plot_df["doomscroller"] == group, kde_var]
                .dropna()
                .to_numpy()
            )

            if len(values) < 2 or np.std(values) == 0:
                continue

            kde = gaussian_kde(values)

            grid = np.linspace(
                values.min(),
                values.max(),
                200
            )

            fig_kde.add_trace(
                go.Scatter(
                    x=grid,
                    y=kde(grid),
                    mode="lines",
                    name=group,
                    fill="tozeroy",
                    line=dict(color=group_colors[group], width=3)
                )
            )

        fig_kde.update_layout(
            **CHART_LAYOUT,
            height=500,
            title=f"{selected_kde.split(' (')[0]} by Doomscroller Status",
            xaxis_title=selected_kde,
            yaxis_title="Estimated Density",
            legend_title="Doomscroller"
        )

        st.plotly_chart(fig_kde, width="stretch", theme=None)

    # ==========================================
    # DOOMSCROLLER COMPARISON (BOOTSTRAP)
    # ==========================================

    st.divider()
    st.header("Doomscrollers vs. Non-Doomscrollers")

    doom_summary, doom_boot = doomscroll_bootstrap(DATA_PATH)
    doom_summary = doom_summary.copy()
    n_doom_people = int((df["doomscroller"] == "Yes").sum())
    n_non_people = int((df["doomscroller"] == "No").sum())

    st.write(
        f"Do the **{n_doom_people} doomscrollers** really sleep differently "
        f"from the **{n_non_people} non-doomscrollers**, or could the gaps in "
        "the EDA charts be chance? We **bootstrap** each group 5,000 times "
        "(resampling people with replacement) to get a confidence interval "
        f"for the difference in means on {len(doom_summary)} sleep outcomes."
    )

    st.caption(
        "Doomscrollers also differ in other ways (for example, more bedtime "
        "screen time), so these gaps show an association with doomscrolling, "
        "not proof that it causes worse sleep. The calculations use the full "
        "data (1,000 observations), where sleep quality score is missing for "
        "40 respondents. *Note: This section uses the self-reported "
        "doomscroller label, unlike the cluster comparison in Model 5, which "
        "uses groups the model found on its own.*"
    )

    doom_adjust = st.toggle(
        "Adjust for multiple comparisons (Bonferroni)",
        key="doom_bonferroni",
        help=(
            f"With {len(doom_summary)} comparisons, one could look significant "
            "by chance. Bonferroni widens every interval to a "
            f"{1 - 0.05 / len(doom_summary):.1%} level to guard against this."
        )
    )

    doom_alpha = 0.05 / len(doom_summary) if doom_adjust else 0.05
    doom_level = f"{1 - doom_alpha:.1%}" if doom_adjust else "95%"

    doom_summary["lo"] = doom_boot.quantile(doom_alpha / 2).to_numpy()
    doom_summary["hi"] = doom_boot.quantile(1 - doom_alpha / 2).to_numpy()
    doom_summary["significant"] = (doom_summary["lo"] > 0) | (doom_summary["hi"] < 0)
    doom_summary["result"] = np.select(
        [doom_summary["significant"] & (doom_summary["diff"] > 0),
         doom_summary["significant"] & (doom_summary["diff"] < 0)],
        ["Higher for doomscrollers", "Higher for non-doomscrollers"],
        default="Not significant"
    )
    doom_summary["size"] = doom_summary["d"].map(effect_label)
    doom_summary["plain"] = [
        plain_difference(v, d, m)
        for v, d, m in zip(doom_summary["variable"], doom_summary["diff"],
                           doom_summary["mean_non"])
    ]

    largest = doom_summary.loc[doom_summary["d"].abs().idxmax()]

    # ------------------------------------------
    # HEADLINE NUMBERS
    # ------------------------------------------

    d1, d2, d3, d4 = st.columns(4)

    d1.metric("Outcomes Compared", len(doom_summary), border=True)
    d2.metric(
        "Significant Differences",
        f"{int(doom_summary['significant'].sum())} of {len(doom_summary)}",
        help=f"Confidence intervals at the {doom_level} level that exclude zero.",
        border=True
    )
    d3.metric(
        "Largest Effect",
        f"d = {largest['d']:.2f}",
        help=(
            f"{largest['label']}: a {largest['size']} effect. Cohen's d is the "
            "difference in standard deviations (0.2 small, 0.5 medium, "
            "0.8 large)."
        ),
        border=True
    )
    d4.metric("Bootstrap Resamples", "5,000", border=True)

    # ------------------------------------------
    # EFFECT SIZES  |  TAKEAWAY
    # ------------------------------------------

    effect_left, effect_right = st.columns([3, 2], gap="medium")

    with effect_left:

        st.subheader("How Big Are the Differences?")

        sized = doom_summary.reindex(
            doom_summary["d"].abs().sort_values().index
        )

        fig_d = go.Figure(go.Bar(
            x=sized["d"],
            y=sized["label"],
            orientation="h",
            marker_color=[DOOM_COLORS[r] for r in sized["result"]],
            text=[f"{d:+.2f} ({s})" for d, s in zip(sized["d"], sized["size"])],
            textposition="outside",
            hovertemplate="%{y}<br>d = %{x:.2f}<extra></extra>"
        ))
        for edge in [-0.8, -0.5, -0.2, 0.2, 0.5, 0.8]:
            fig_d.add_vline(x=edge, line_dash="dot", line_color="#CBD5E1", line_width=1)
        fig_d.add_vline(x=0, line_color="#253247", line_width=1)
        limit = max(1.2, float(sized["d"].abs().max()) * 1.7)
        fig_d.update_xaxes(range=[-limit, limit])
        fig_d.update_traces(cliponaxis=False)
        fig_d.update_layout(
            **CHART_LAYOUT,
            height=420,
            title="Effect Size (Cohen's d)",
            xaxis_title="Difference (pooled standard deviations)"
        )

        st.plotly_chart(fig_d, width="stretch", theme=None)

        st.caption(
            "Dotted lines mark small (0.2), medium (0.5) and large (0.8) "
            "effects. Blue means higher for doomscrollers, orange higher for "
            "non-doomscrollers."
        )

    with effect_right:

        st.subheader("Takeaway")

        s_doom = doom_summary.set_index("variable")
        n_sig = int(doom_summary["significant"].sum())

        st.info(
            f"**{n_sig} of {len(doom_summary)}** outcomes differ significantly. "
            f"Doomscrollers get about **{abs(s_doom.loc['sleep_hours_per_night', 'diff']) * 60:.0f} "
            f"fewer minutes** of sleep a night, take "
            f"**{s_doom.loc['sleep_latency_minutes', 'diff']:.0f} minutes longer** to "
            f"fall asleep, and wake up more often "
            f"({s_doom.loc['number_of_night_wakeups', 'mean_doom']:.1f} vs. "
            f"{s_doom.loc['number_of_night_wakeups', 'mean_non']:.1f} times a night)."
        )

        bigger = doom_summary[doom_summary["size"].isin(["medium", "large"])]
        if len(bigger):
            st.caption(
                "By effect size, "
                + "; ".join(f"{r.label.lower()} is {r.size} (d = {r.d:+.2f})"
                            for r in bigger.itertuples())
                + "."
            )

    # ------------------------------------------
    # CONFIDENCE INTERVALS, ONE PER OUTCOME
    # ------------------------------------------

    st.subheader("Difference in Means With Confidence Intervals")

    numeric = doom_summary

    for start in range(0, len(numeric), 3):
        ci_cols = st.columns(3, gap="medium")
        for col, (_, row) in zip(ci_cols, numeric.iloc[start:start + 3].iterrows()):
            with col:
                color = DOOM_COLORS[row["result"]]
                fig_ci = go.Figure(go.Scatter(
                    x=[row["diff"]],
                    y=[""],
                    mode="markers",
                    marker=dict(color=color, size=13),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[row["hi"] - row["diff"]],
                        arrayminus=[row["diff"] - row["lo"]],
                        color=color,
                        thickness=3,
                        width=8
                    ),
                    hovertemplate=(
                        f"Difference: {row['diff']:.2f}<br>"
                        f"CI: {row['lo']:.2f} to {row['hi']:.2f}<extra></extra>"
                    )
                ))
                fig_ci.add_vline(x=0, line_dash="dash", line_color="#64748B")
                span = max(abs(row["lo"]), abs(row["hi"])) * 1.25
                fig_ci.update_xaxes(range=[-span, span])
                fig_ci.update_layout(
                    **{k: v for k, v in CHART_LAYOUT.items() if k != "margin"},
                    height=200,
                    margin=dict(l=20, r=20, t=60, b=40),
                    title=dict(
                        text=f"{row['label']}<br><sup>{row['plain']}</sup>",
                        font_size=14
                    ),
                    showlegend=False
                )
                st.plotly_chart(fig_ci, width="stretch", theme=None)

    st.caption(
        f"Dots are the observed difference (doomscrollers minus "
        f"non-doomscrollers); bars are the {doom_level} bootstrap confidence "
        "interval. The dashed line is no difference. Each chart has its own "
        "scale and units."
    )

    # ------------------------------------------
    # RESULTS TABLE
    # ------------------------------------------

    st.subheader("All Results")

    doom_table = pd.DataFrame({
        "Outcome": doom_summary["label"],
        "Doomscrollers": doom_summary["mean_doom"].map("{:.2f}".format),
        "Non-Doomscrollers": doom_summary["mean_non"].map("{:.2f}".format),
        "Difference": doom_summary["plain"],
        "CI": [f"{lo:+.2f} to {hi:+.2f}" for lo, hi in zip(doom_summary["lo"], doom_summary["hi"])],
        "Cohen's d": [f"{d:+.2f} ({sz})" for d, sz in zip(doom_summary["d"], doom_summary["size"])],
        "Significant": np.where(doom_summary["significant"], "Yes", "No"),
    })

    st.dataframe(style_table(doom_table), width="stretch", hide_index=True)


# ==================================================
# TRAIN THE MODELS (WITH A PROGRESS BAR)
# ==================================================
# Normally the results come from model_results.pkl (see precompute.py)
# and load instantly, so no bar appears. The bar only shows if that file
# is missing or out of date and the models have to be trained here.
# Runs after the EDA tab so it can be read while models train.

# (label, function, rough seconds it takes on first load)
MODEL_STEPS = [
    ("linear regression", get_linear_results, 2),
    ("logistic regression", get_logistic_results, 200),
    ("KNN", get_knn_results, 35),
    ("hierarchical clustering", get_clustering_results, 3),
    ("bootstrap comparison", get_bootstrap_results, 1),
]

model_status = get_model_status()

if load_saved_results() is not None:
    model_status["ready"] = True

if not model_status["ready"]:

    total_seconds = sum(seconds for _, _, seconds in MODEL_STEPS)
    done_seconds = 0

    for step, (label, train, seconds) in enumerate(MODEL_STEPS, start=1):

        left = total_seconds - done_seconds
        time_left = f"about {left // 60} min {left % 60} sec" if left >= 60 else f"about {left} sec"

        loading_slot.progress(
            done_seconds / total_seconds,
            text=(
                f"Training models, step {step} of {len(MODEL_STEPS)}: {label} "
                f"({time_left} left, first load only). The Dataset Overview "
                f"tab is ready while you wait."
            )
        )

        train(CLEAN_PATH)
        done_seconds += seconds

    model_status["ready"] = True

loading_slot.empty()


# ==================================================
# TAB 2: LINEAR REGRESSION
# ==================================================

with tab2:

    st.header("Model 1: Linear Regression")

    st.write(
        "How many **hours of sleep** does someone get per night, based on "
        "their screen time, doomscrolling, lifestyle, and demographics? "
        "We fit an ordinary linear regression first, then a **Lasso** "
        "version that shrinks weak predictors to zero."
    )

    lin = get_linear_results(CLEAN_PATH)

    ols = lin["ols"]
    lasso = lin["lasso"]

    # Adjusted R², computed as in 03_Lasso_Regularization/Sleep_LR_V1_lasso.ipynb:
    # n = all 960 observations, k = predictors in the model
    ols_adj, lasso_adj = adjusted_r2(lin)

    sub_ols, sub_lasso = st.tabs(
        ["No Regularization", "Lasso Regularization"]
    )

    # ------------------------------------------
    # NO REGULARIZATION
    # ------------------------------------------

    with sub_ols:

        l1, l2, l3, l4 = st.columns(4)

        l1.metric(
            "Test Adjusted R²",
            f"{ols_adj['test']:.2f}",
            help=(
                f"Share of the variation in sleep hours explained, adjusted "
                f"for the number of predictors (train adjusted R² = "
                f"{ols_adj['train']:.2f})."
            ),
            border=True
        )
        l2.metric(
            "Test RMSE",
            f"{ols['test']['rmse']:.2f} hrs",
            help="Typical size of a prediction error, in hours.",
            border=True
        )
        l3.metric(
            "Test MAE",
            f"{ols['test']['mae']:.2f} hrs",
            help="Average absolute prediction error, in hours.",
            border=True
        )
        l4.metric("Predictors", ols["n_features"], border=True)

        fit_left, fit_right = st.columns(2, gap="medium")

        with fit_left:
            st.subheader("Predicted vs. Actual")
            st.plotly_chart(
                predicted_vs_actual_chart(ols["predictions"]),
                width="stretch",
                theme=None
            )

        with fit_right:
            st.subheader("Residuals")
            st.plotly_chart(
                residual_chart(ols["predictions"]),
                width="stretch",
                theme=None
            )

        coef_left, coef_right = st.columns([3, 2], gap="medium")

        with coef_left:
            st.subheader("Strongest Predictors")
            st.plotly_chart(
                coefficient_chart(ols["coefs"], "Top 10 Coefficients"),
                width="stretch",
                theme=None
            )
            st.caption(COEF_NOTE)

        with coef_right:
            st.subheader("Takeaway")

            top_ols = ols["coefs"].loc[ols["coefs"]["coef"].abs().idxmax()]

            st.info(
                f"The model explains about **{ols_adj['test']:.0%}** of the "
                f"variation in sleep hours, and its predictions are off by "
                f"about **{ols['test']['mae']:.1f} hours** on average. "
                f"**{top_ols['feature']}** is the strongest predictor: each "
                f"standard deviation more is linked to "
                f"{abs(top_ols['coef']) * 60:.0f} fewer minutes of sleep."
            )

            st.caption(
                f"Train adjusted R² ({ols_adj['train']:.2f}) is higher than test "
                f"adjusted R² ({ols_adj['test']:.2f}) — a sign that some of the "
                f"{ols['n_features']} predictors are fitting noise. Lasso "
                "addresses this in the regularized model."
            )

    # ------------------------------------------
    # LASSO REGULARIZATION
    # ------------------------------------------

    with sub_lasso:

        z1, z2, z3, z4 = st.columns(4)

        z1.metric(
            "Test Adjusted R²",
            f"{lasso_adj['test']:.2f}",
            delta=f"{lasso_adj['test'] - ols_adj['test']:+.3f} vs. no regularization",
            help=(
                "R² adjusted for the number of predictors Lasso kept "
                f"(train adjusted R² = {lasso_adj['train']:.2f})."
            ),
            border=True
        )
        z2.metric(
            "Test RMSE",
            f"{lasso['test']['rmse']:.2f} hrs",
            delta=f"{lasso['test']['rmse'] - ols['test']['rmse']:+.3f} hrs",
            delta_color="inverse",
            border=True
        )
        z3.metric(
            "Chosen Alpha",
            f"{lasso['alpha']:.3f}",
            help="Penalty strength, chosen by 5-fold cross-validation.",
            border=True
        )
        z4.metric(
            "Predictors Kept",
            f"{lasso['n_kept']} of {lasso['n_features']}",
            border=True
        )

        tune_left, tune_right = st.columns(2, gap="medium")

        with tune_left:

            st.subheader("Choosing the Penalty")

            cv = lasso["cv_curve"]

            fig_cv = go.Figure()
            fig_cv.add_trace(go.Scatter(
                x=np.concatenate([cv["alpha"], cv["alpha"][::-1]]),
                y=np.concatenate([cv["mse_mean"] + cv["mse_std"],
                                  (cv["mse_mean"] - cv["mse_std"])[::-1]]),
                fill="toself",
                fillcolor="rgba(68, 119, 170, 0.15)",
                line=dict(width=0),
                hoverinfo="skip",
                name="±1 SD across folds"
            ))
            fig_cv.add_trace(go.Scatter(
                x=cv["alpha"],
                y=cv["mse_mean"],
                mode="lines",
                line=dict(color="#4477AA", width=3),
                name="Mean CV error"
            ))
            fig_cv.add_vline(
                x=lasso["alpha"],
                line_dash="dash",
                line_color="#EE8866",
                annotation_text=f"Chosen alpha = {lasso['alpha']:.3f}",
                annotation_position="top right"
            )
            fig_cv.update_xaxes(type="log", title="Alpha (penalty strength, log scale)")
            fig_cv.update_layout(
                **CHART_LAYOUT,
                height=420,
                title="Cross-Validated Error vs. Alpha",
                yaxis_title="Cross-Validated MSE",
                legend=dict(orientation="h", y=-0.25)
            )

            st.plotly_chart(fig_cv, width="stretch", theme=None)

        with tune_right:

            st.subheader("Coefficients Shrinking to Zero")

            paths = lasso["paths"]
            kept = lasso["coefs"].loc[lasso["coefs"]["coef"] != 0, "feature"]

            fig_path = go.Figure()

            # Dropped predictors in light gray, kept ones in color
            for feature in paths.columns.drop("alpha"):
                is_kept = feature in set(kept)
                fig_path.add_trace(go.Scatter(
                    x=paths["alpha"],
                    y=paths[feature],
                    mode="lines",
                    name=feature,
                    showlegend=False,
                    line=dict(
                        color="#4477AA" if is_kept else "#CBD5E1",
                        width=2.5 if is_kept else 1
                    ),
                    hovertemplate=f"{feature}<br>coef = %{{y:.3f}}<extra></extra>"
                ))

            fig_path.add_vline(
                x=lasso["alpha"],
                line_dash="dash",
                line_color="#EE8866",
                annotation_text=f"{lasso['n_kept']} predictors kept",
                annotation_position="top left"
            )
            fig_path.add_hline(y=0, line_color="#94A3B8", line_width=1)
            fig_path.update_xaxes(
                type="log",
                autorange="reversed",
                title="Alpha (penalty gets weaker →)"
            )
            fig_path.update_layout(
                **CHART_LAYOUT,
                height=420,
                title="Lasso Coefficient Paths (kept predictors in blue)",
                yaxis_title="Coefficient"
            )

            st.plotly_chart(fig_path, width="stretch", theme=None)

        compare_left, compare_right = st.columns([3, 2], gap="medium")

        with compare_left:

            st.subheader("Before and After Lasso")

            both = ols["coefs"].merge(
                lasso["coefs"], on="feature", suffixes=("_ols", "_lasso")
            )

            # Every predictor Lasso kept, plus the largest unregularized ones
            show = both[
                (both["coef_lasso"] != 0)
                | both["coef_ols"].abs().isin(
                    both["coef_ols"].abs().nlargest(8)
                )
            ].copy()
            show = show.reindex(show["coef_ols"].abs().sort_values().index)

            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(
                y=show["feature"],
                x=show["coef_ols"],
                orientation="h",
                name="No Regularization",
                marker_color="#CBD5E1"
            ))
            fig_cmp.add_trace(go.Bar(
                y=show["feature"],
                x=show["coef_lasso"],
                orientation="h",
                name="Lasso",
                marker_color="#4477AA"
            ))
            fig_cmp.update_layout(
                **CHART_LAYOUT,
                height=520,
                barmode="group",
                title="Coefficients: No Regularization vs. Lasso",
                xaxis_title="Change in Sleep Hours",
                legend=dict(orientation="h", y=-0.15)
            )

            st.plotly_chart(fig_cmp, width="stretch", theme=None)
            st.caption(
                "Predictors with no blue bar were dropped by Lasso "
                "(coefficient set to zero). " + COEF_NOTE
            )

        with compare_right:

            st.subheader("Takeaway")

            top_lasso = lasso["coefs"].loc[lasso["coefs"]["coef"].abs().idxmax()]

            st.info(
                f"Lasso keeps only **{lasso['n_kept']} of "
                f"{lasso['n_features']}** predictors and still predicts "
                f"slightly better on new data (test adjusted R² "
                f"{lasso_adj['test']:.2f} vs. {ols_adj['test']:.2f}). "
                f"**{top_lasso['feature']}** dominates: each standard "
                f"deviation more is linked to "
                f"{abs(top_lasso['coef']) * 60:.0f} fewer minutes of sleep."
            )

            st.caption(
                f"The gap between train and test adjusted R² shrinks from "
                f"{ols_adj['train'] - ols_adj['test']:.2f} to "
                f"{lasso_adj['train'] - lasso_adj['test']:.2f}, so the "
                "simpler model generalizes better. Most demographic and "
                "device effects in the unregularized model were noise."
            )


# ==================================================
# TAB 3: LOGISTIC REGRESSION (BINNED SLEEP HOURS)
# ==================================================

with tab3:

    st.header("Model 2: Logistic Regression (Binned Sleep Hours)")

    st.write(
        "Instead of predicting an exact number, logistic regression "
        "predicts which **group** someone falls into. Hours of sleep per "
        "night are split into **six bins**, from under 6.5 hours to over "
        "8.5 hours, chosen so the groups are fairly even in size. With six "
        "groups, guessing gets only about one in four right. The model uses "
        "**Lasso** regularization, which shrinks weak predictors to zero."
    )

    logit = get_logistic_results(CLEAN_PATH)

    render_logistic(logit["hours"], "hours", "Sleep Hours Group",
                    show_unregularized=False)


# ==================================================
# TAB 4: LOGISTIC REGRESSION (BINNED SLEEP SCORES)
# ==================================================

with tab4:

    st.header("Model 3: Logistic Regression (Binned Sleep Scores)")

    st.write(
        "Instead of predicting an exact number, logistic regression "
        "predicts which **group** someone falls into. Sleep quality scores "
        "are grouped into **Poor (2–3)**, **Good (4)**, and **Best (5)**. "
        "Almost everyone scores a 5, so always guessing Best is already very "
        "accurate; macro F1 and log loss show whether the model does better "
        "than that. Use the switch to compare the model with and without "
        "**Lasso** regularization."
    )

    logit = get_logistic_results(CLEAN_PATH)

    render_logistic(logit["quality"], "quality", "Sleep Quality Group")


# ==================================================
# TAB 5: KNN
# ==================================================

with tab5:

    st.header("Model 4: K-Nearest Neighbors")

    st.write(
        "Can we predict whether someone's sleep quality score is "
        "**Poor (2–3), Good (4), or Best (5)** from their screen time, "
        "doomscrolling, lifestyle, and demographics? KNN classifies "
        "each person by looking at the most similar people in the "
        "training data. These are the same groups as the sleep quality "
        "logistic regression, and most people are in Best. **No sleep "
        "variables** (i.e., hours, latency, wakeups, fatigue, sleep debt) are used "
        "as predictors, so the model can't lean on other sleep measures."
    )

    knn = get_knn_results(CLEAN_PATH)

    # ------------------------------------------
    # HEADLINE NUMBERS
    # ------------------------------------------

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Test Accuracy",
        f"{knn['test_accuracy']:.0%}",
        delta=f"{knn['test_accuracy'] - knn['baseline_accuracy']:+.1%} vs. baseline",
        border=True
    )
    m2.metric(
        "Baseline Accuracy",
        f"{knn['baseline_accuracy']:.0%}",
        help="Always guessing the most common group (Best).",
        border=True
    )
    m3.metric(
        "Best k (Neighbors)",
        knn["best_k"],
        help=(
            f"Chosen by 5-fold cross-validation ({knn['best_weights']} "
            f"weights, CV accuracy {knn['cv_accuracy']:.1%})."
        ),
        border=True
    )
    m4.metric(
        "Balanced Accuracy",
        f"{knn['balanced_accuracy']:.0%}",
        delta=f"{knn['balanced_accuracy'] - 1 / 3:+.1%} vs. guessing",
        help=(
            "Average recall across the three groups, so the small Poor and "
            "Good groups count as much as Best. Guessing scores 33%."
        ),
        border=True
    )

    # ------------------------------------------
    # ACCURACY VS K  |  CONFUSION MATRIX
    # ------------------------------------------

    knn_left, knn_right = st.columns(2, gap="medium")

    with knn_left:

        st.subheader("Choosing k")

        curve = knn["cv_curve"].copy()
        curve["weights"] = curve["weights"].str.title()

        fig_k = px.line(
            curve,
            x="k",
            y="cv_accuracy",
            color="weights",
            color_discrete_map={"Uniform": "#4477AA", "Distance": "#EE8866"},
            labels={
                "k": "k (number of neighbors)",
                "cv_accuracy": "Cross-Validation Accuracy",
                "weights": "Weights"
            },
            title="Cross-Validated Accuracy vs. k"
        )

        fig_k.add_vline(
            x=knn["best_k"],
            line_dash="dash",
            line_color="#64748B",
            annotation_text=f"Best k = {knn['best_k']}",
            annotation_position="top left"
        )

        fig_k.update_yaxes(tickformat=".0%")
        fig_k.update_layout(**CHART_LAYOUT, height=420)

        st.plotly_chart(fig_k, width="stretch", theme=None)

    with knn_right:

        st.subheader("Where the Model Gets Confused")

        fig_cm = px.imshow(
            knn["confusion"],
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual", color="People"),
            title=f"Confusion Matrix (Test Set, n = {knn['n_test']})"
        )

        fig_cm.update_layout(**CHART_LAYOUT, height=420)
        fig_cm.update_traces(textfont_size=16)

        st.plotly_chart(fig_cm, width="stretch", theme=None)

    # ------------------------------------------
    # RECALL BY CATEGORY  |  TAKEAWAY
    # ------------------------------------------

    recall_left, recall_right = st.columns([3, 2], gap="medium")

    with recall_left:

        st.subheader("How Often Each Group Is Identified")

        recall = knn["recall"].rename("recall").reset_index()
        recall.columns = ["category", "recall"]

        fig_recall = px.bar(
            recall,
            x="recall",
            y="category",
            orientation="h",
            color="category",
            color_discrete_map=LOGIT_GROUP_COLORS,
            text=recall["recall"].map("{:.0%}".format),
            labels={"recall": "Recall (share correctly identified)", "category": ""},
            title="Recall by Sleep Quality Group"
        )

        fig_recall.update_xaxes(tickformat=".0%", range=[0, 1])
        fig_recall.update_layout(**CHART_LAYOUT, height=300, showlegend=False)

        st.plotly_chart(fig_recall, width="stretch", theme=None)

    with recall_right:

        st.subheader("Takeaway")

        r = knn["recall"]
        share_best = knn["class_counts"]["Best"] / knn["class_counts"].sum()

        st.info(
            f"KNN gets **{knn['test_accuracy']:.0%}** of test cases right, "
            f"about the same as **{knn['baseline_accuracy']:.0%}** for always "
            f"guessing Best. Because {share_best:.0%} of people are in Best, "
            f"it finds **{r['Best']:.0%}** of Best sleepers but only "
            f"**{r['Good']:.0%}** of Good and **{r['Poor']:.0%}** of Poor, so "
            f"balanced accuracy is just {knn['balanced_accuracy']:.0%}."
        )

        st.caption(
            "With sleep variables left out, behavior and demographics alone "
            "aren't enough for KNN to tell the sleep quality groups apart."
        )


# ==================================================
# TAB 6: HIERARCHICAL CLUSTERING
# ==================================================

with tab6:

    st.header("Model 5: Hierarchical Clustering")

    st.write(
        "Using only behavior and demographics, with **no sleep variables**, "
        "do people fall into natural groups? Hierarchical clustering "
        "repeatedly merges the most similar people (Gower distance, "
        "complete linkage) into a tree, which we cut into clusters. Because "
        "sleep was left out, any sleep difference between the clusters is "
        "not built in."
    )

    hc = get_clustering_results(CLEAN_PATH)

    sub_clusters, sub_boot = st.tabs(
        ["Cluster Results", "Bootstrap Comparison"]
    )

    # ==========================================
    # CLUSTER RESULTS
    # ==========================================

    with sub_clusters:

        sizes = hc["sizes"]
        profile = hc["profile"]
        cluster_names = {
            c: f"Cluster {c} (n = {sizes[c]})" for c in sizes.index
        }

        # ------------------------------------------
        # HEADLINE NUMBERS
        # ------------------------------------------

        h1, h2, h3, h4 = st.columns(4)

        h1.metric("Clusters", len(sizes), border=True)
        h2.metric("Cluster 1 Size", sizes[1], border=True)
        h3.metric("Cluster 2 Size", sizes[2], border=True)
        h4.metric(
            "Silhouette Score",
            f"{hc['silhouette']:.2f}",
            help=(
                "How cleanly the clusters separate, from -1 to 1. "
                "Values near 0 mean the groups overlap a lot."
            ),
            border=True
        )

        # ------------------------------------------
        # DENDROGRAM  |  SILHOUETTE VS K
        # ------------------------------------------

        tree_left, tree_right = st.columns([3, 2], gap="medium")

        with tree_left:

            st.subheader("The Cluster Tree")


            fig_tree = go.Figure()

            for xs, ys in zip(hc["dendro_icoord"], hc["dendro_dcoord"]):
                fig_tree.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        line=dict(color="#4477AA", width=1.5),
                        hoverinfo="skip",
                        showlegend=False
                    )
                )

            # Height where the tree splits into 2 clusters
            cut_height = sorted(max(d) for d in hc["dendro_dcoord"])[-2:]
            fig_tree.add_hline(
                y=sum(cut_height) / 2,
                line_dash="dash",
                line_color="#EE8866",
                annotation_text="Cut into 2 clusters",
                annotation_position="top right"
            )

            fig_tree.update_layout(
                **CHART_LAYOUT,
                height=420,
                title="Dendrogram (top 30 branches)",
                xaxis=dict(showticklabels=False, title="People (grouped)"),
                yaxis_title="Gower Dissimilarity"
            )

            st.plotly_chart(fig_tree, width="stretch", theme=None)

        with tree_right:

            st.subheader("Why 2 Clusters?")

            sil = hc["silhouettes"]

            fig_sil = px.line(
                sil,
                x="K",
                y="silhouette",
                markers=True,
                labels={"K": "Number of Clusters", "silhouette": "Average Silhouette"},
                title="Silhouette Score vs. Number of Clusters"
            )
            fig_sil.update_traces(line_color="#4477AA")
            fig_sil.add_vline(x=2, line_dash="dash", line_color="#64748B")
            fig_sil.update_xaxes(dtick=1)
            fig_sil.update_layout(**CHART_LAYOUT, height=420)

            st.plotly_chart(fig_sil, width="stretch", theme=None)

            best = sil.loc[sil["silhouette"].idxmax()]
            st.caption(
                "The silhouette score measures how well each person fits "
                "their own cluster compared with the nearest other cluster "
                "(from −1 to 1; higher is better). "
                f"{int(best['K'])} clusters give the highest average score "
                f"({best['silhouette']:.3f}), so the tree is cut into "
                f"{int(best['K'])} groups. Every score is close to 0, though, "
                "so even the best split has groups that overlap significantly."
            )

        # ------------------------------------------
        # WHAT SEPARATES THE CLUSTERS  |  SLEEP QUALITY
        # ------------------------------------------

        sep_left, sep_right = st.columns(2, gap="medium")

        with sep_left:

            st.subheader("What Separates the Clusters")

            top_diff = profile["std_diff"].head(10).iloc[::-1].rename("std_diff").reset_index()
            top_diff.columns = ["variable", "std_diff"]
            top_diff["label"] = top_diff["variable"].str.replace("_", " ").str.title()
            top_diff["direction"] = np.where(
                top_diff["std_diff"] > 0, "Higher in Cluster 2", "Higher in Cluster 1"
            )

            fig_sep = px.bar(
                top_diff,
                x="std_diff",
                y="label",
                orientation="h",
                color="direction",
                color_discrete_map={
                    "Higher in Cluster 2": CLUSTER_COLORS[2],
                    "Higher in Cluster 1": CLUSTER_COLORS[1]
                },
                labels={
                    "std_diff": "Difference (standard deviations)",
                    "label": "",
                    "direction": ""
                },
                title="Top 10 Differences Between Clusters"
            )

            # Keep bars sorted by size (largest at top), not grouped by color
            fig_sep.update_yaxes(
                categoryorder="array",
                categoryarray=top_diff["label"].tolist()
            )

            fig_sep.update_layout(
                **CHART_LAYOUT,
                height=460,
                legend=dict(orientation="h", y=-0.2)
            )

            st.plotly_chart(fig_sep, width="stretch", theme=None)

        with sep_right:

            st.subheader("Sleep Quality by Cluster")

            quality = (
                hc["quality_by_cluster"]
                .rename(index=cluster_names)
                .reset_index()
                .melt(id_vars="cluster", var_name="category", value_name="share")
            )

            fig_quality = px.bar(
                quality,
                x="cluster",
                y="share",
                color="category",
                color_discrete_map={
                    g: LOGIT_GROUP_COLORS[g.split(" ")[0]] for g in models.QUALITY_ORDER
                },
                category_orders={"category": models.QUALITY_ORDER},
                text=quality["share"].map("{:.0%}".format),
                labels={"cluster": "", "share": "Share of Cluster",
                        "category": "Sleep Quality Score"}
            )

            fig_quality.update_yaxes(tickformat=".0%")
            fig_quality.update_traces(textfont_size=14)
            fig_quality.update_layout(**CHART_LAYOUT, height=460)

            st.plotly_chart(fig_quality, width="stretch", theme=None)

            scores = df["sleep_quality_score"].dropna()
            st.caption(
                "These groups come from binned sleep quality scores: Poor "
                "(2–3), Good (4), and Best (5) (the same bins used in the KNN "
                "and logistic regression models). As the EDA shows, the scores "
                f"are heavily skewed: {(scores == 5).mean():.0%} of people "
                f"scored a 5 and only {scores.isin([2, 3]).mean():.0%} scored "
                "2–3, so the Poor group is small."
            )

        # ------------------------------------------
        # COMPARE ONE VARIABLE  |  TAKEAWAY
        # ------------------------------------------

        box_left, box_right = st.columns([3, 2], gap="medium")

        with box_left:

            st.subheader("Compare the Clusters")

            box_options = {
                v.replace("_", " ").title(): v
                for v in profile.index[:8]
                if v != "doomscroller"
            }

            selected_box = st.selectbox(
                "Choose a Variable",
                list(box_options.keys()),
                key="cluster_box_var"
            )

            box_df = hc["data"].assign(
                cluster_name=hc["data"]["cluster"].map(cluster_names)
            )

            fig_box = px.box(
                box_df,
                x="cluster_name",
                y=box_options[selected_box],
                color="cluster",
                color_discrete_map=CLUSTER_COLORS,
                labels={"cluster_name": "", box_options[selected_box]: selected_box},
                title=f"{selected_box} by Cluster"
            )

            fig_box.update_layout(**CHART_LAYOUT, height=400, showlegend=False)

            st.plotly_chart(fig_box, width="stretch", theme=None)

        with box_right:

            st.subheader("Takeaway")

            data_hc = hc["data"]
            doom_share = data_hc.groupby("cluster")["doomscroller"].mean()
            poor_share = hc["quality_by_cluster"]["Poor (2-3)"]
            best_share = hc["quality_by_cluster"]["Best (5)"]
            debt = hc["outcome_means"]["weekly_sleep_debt_hours"]

            st.info(
                f"The clusters split people by doomscrolling: "
                f"**{doom_share[2]:.0%}** of Cluster 2 are doomscrollers, "
                f"compared with **{doom_share[1]:.0%}** of Cluster 1. "
                f"Cluster 2 also sleeps worse: **{poor_share[2]:.0%}** have a "
                f"Poor sleep quality score of 2-3 (vs. {poor_share[1]:.0%}), only "
                f"{best_share[2]:.0%} have the Best score of 5 (vs. {best_share[1]:.0%}), "
                f"and they carry {debt[2]:.1f} hours of weekly sleep debt "
                f"(vs. {debt[1]:.1f})."
            )

            st.caption(
                f"The silhouette score of {hc['silhouette']:.2f} is low, so "
                "the two groups overlap significantly (many people could fit in "
                "either cluster)."
            )

    # ==========================================
    # BOOTSTRAP COMPARISON OF THE TWO CLUSTERS
    # ==========================================

    with sub_boot:

        boot = get_bootstrap_results(CLEAN_PATH)
        summary = boot["summary"].copy()
        boot_diffs = boot["boot"]
        n_1, n_2 = boot["sizes"][1], boot["sizes"][2]

        st.write(
            "The hierarchical clustering split people into two groups: "
            f"**Cluster 1** (n = {n_1}, lighter bedtime phone use) and "
            f"**Cluster 2** (n = {n_2}, heavier bedtime phone use). We "
            f"**bootstrap** each group {boot['n_boot']:,} times "
            "(resampling people with replacement) to get a confidence "
            "interval for the difference in means on every variable."
        )

        st.caption(
            "This works like an A/B test, but the groups come from the "
            "clustering rather than random assignment, so the differences "
            "are associations, not causal effects."
        )

        adjust = st.toggle(
            "Adjust for multiple comparisons (Bonferroni)",
            help=(
                f"With {len(summary)} comparisons, a few could look "
                "significant by chance. Bonferroni widens every interval "
                f"to a {1 - 0.05 / len(summary):.1%} level to guard against this."
            )
        )

        alpha = 0.05 / len(summary) if adjust else 0.05
        level = 1 - alpha

        summary["lo"] = boot_diffs.quantile(alpha / 2).to_numpy()
        summary["hi"] = boot_diffs.quantile(1 - alpha / 2).to_numpy()
        summary["significant"] = (summary["lo"] > 0) | (summary["hi"] < 0)
        summary["std_diff"] = summary["diff"] / summary["sd"]
        summary["std_lo"] = summary["lo"] / summary["sd"]
        summary["std_hi"] = summary["hi"] / summary["sd"]
        summary["result"] = np.select(
            [summary["significant"] & (summary["diff"] > 0),
             summary["significant"] & (summary["diff"] < 0)],
            ["Higher in Cluster 2", "Higher in Cluster 1"],
            default="Not significant"
        )

        # ------------------------------------------
        # HEADLINE NUMBERS
        # ------------------------------------------

        a1, a2, a3, a4 = st.columns(4)

        a1.metric("Variables Compared", len(summary), border=True)
        a2.metric(
            "Significant Differences",
            f"{summary['significant'].sum()} of {len(summary)}",
            border=True
        )
        a3.metric("Bootstrap Resamples", f"{boot['n_boot']:,}", border=True)
        a4.metric(
            "Confidence Level",
            f"{level:.1%}" if adjust else "95%",
            border=True
        )

        # ------------------------------------------
        # SLEEP OUTCOMES  |  TAKEAWAY
        # ------------------------------------------

        outcomes = summary[summary["group"].str.startswith("Sleep outcome")]
        inputs = summary[summary["group"] == "Clustering input"]

        out_left, out_right = st.columns([3, 2], gap="medium")

        with out_left:

            st.subheader("Sleep Outcomes")

            st.plotly_chart(
                forest_chart(
                    outcomes,
                    f"Difference in Sleep Outcomes ({level:.1%} CI)"
                    if adjust else "Difference in Sleep Outcomes (95% CI)",
                    height=440
                ),
                width="stretch",
                theme=None
            )

        with out_right:

            st.subheader("Takeaway")

            o = outcomes.set_index("variable")
            n_sig_out = int(outcomes["significant"].sum())

            st.info(
                f"**{n_sig_out} of {len(outcomes)}** sleep outcomes differ "
                f"significantly, even though none of them were used to "
                f"build the clusters. Cluster 2 sleeps about "
                f"**{abs(o.loc['sleep_hours_per_night', 'diff']) * 60:.0f} fewer minutes** "
                f"a night, takes **{o.loc['sleep_latency_minutes', 'diff']:.0f} minutes longer** "
                f"to fall asleep, and carries "
                f"**{o.loc['weekly_sleep_debt_hours', 'diff']:.1f} more hours** of "
                f"weekly sleep debt."
            )

            not_sig = inputs.loc[~inputs["significant"], "label"].tolist()

            st.caption(
                "The clustering inputs below differ partly by design, since "
                "the clusters were formed from them; the sleep outcomes are "
                "the fairer test. "
                + (
                    f"Inputs with no significant difference: "
                    f"{', '.join(not_sig)}."
                    if not_sig else ""
                )
            )

        # ------------------------------------------
        # CLUSTERING INPUTS (FULL WIDTH)
        # ------------------------------------------

        st.subheader("Variables Used to Build the Clusters")

        st.plotly_chart(
            forest_chart(
                inputs,
                f"Difference in Means, Cluster 2 − Cluster 1 "
                f"({level:.1%} CI)" if adjust else
                "Difference in Means, Cluster 2 − Cluster 1 (95% CI)",
                height=640
            ),
            width="stretch",
            theme=None
        )
        st.caption(
            "Differences are shown in standard deviations so variables with "
            "different units fit on one axis. Hover over a point to see the "
            "actual means and difference."
        )

        # ------------------------------------------
        # ONE BOOTSTRAP DISTRIBUTION  |  RESULTS TABLE
        # ------------------------------------------

        dist_left, dist_right = st.columns(2, gap="medium")

        with dist_left:

            st.subheader("Inside the Bootstrap")

            dist_options = dict(zip(summary["label"], summary["variable"]))

            selected_label = st.selectbox(
                "Choose a Variable",
                list(dist_options.keys()),
                index=list(dist_options.values()).index("weekly_sleep_debt_hours"),
                key="bootstrap_var"
            )

            row = summary.set_index("variable").loc[dist_options[selected_label]]

            fig_boot = px.histogram(
                boot_diffs,
                x=dist_options[selected_label],
                nbins=60,
                labels={dist_options[selected_label]:
                        f"Difference in {selected_label} (Cluster 2 − Cluster 1)"},
                title=f"{boot['n_boot']:,} Bootstrapped Differences"
            )
            fig_boot.update_traces(
                marker_color="#4477AA",
                marker_line_color="white",
                marker_line_width=0.5
            )
            for x, name in [(row["lo"], "CI"), (row["hi"], "CI")]:
                fig_boot.add_vline(x=x, line_dash="dash", line_color="#EE8866")
            fig_boot.add_vline(
                x=0,
                line_color="#253247",
                annotation_text="No difference",
                annotation_position="top"
            )
            fig_boot.update_layout(
                **CHART_LAYOUT,
                height=420,
                yaxis_title="Number of Resamples"
            )

            st.plotly_chart(fig_boot, width="stretch", theme=None)

            st.caption(
                f"Dashed orange lines mark the {level:.1%} confidence "
                f"interval: {fmt_value(row['lo'], row.name)} to "
                f"{fmt_value(row['hi'], row.name)}."
                if adjust else
                f"Dashed orange lines mark the 95% confidence interval: "
                f"{fmt_value(row['lo'], row.name)} to "
                f"{fmt_value(row['hi'], row.name)}."
            )

        with dist_right:

            st.subheader("All Results")

            table = pd.DataFrame({
                "Variable": summary["label"],
                "Cluster 1": [fmt_value(v, k) for v, k in zip(summary["mean_1"], summary["variable"])],
                "Cluster 2": [fmt_value(v, k) for v, k in zip(summary["mean_2"], summary["variable"])],
                "Difference": [fmt_value(v, k) for v, k in zip(summary["diff"], summary["variable"])],
                "CI": [
                    f"{fmt_value(lo, k)} to {fmt_value(hi, k)}"
                    for lo, hi, k in zip(summary["lo"], summary["hi"], summary["variable"])
                ],
                "p-value": [
                    "< 0.001" if p < 0.001 else f"{p:.3f}" for p in summary["p_value"]
                ],
                "Significant": np.where(summary["significant"], "Yes", "No"),
            })

            st.dataframe(
                style_table(table),
                width="stretch",
                height=520,
                hide_index=True
            )


# ==================================================
# TAB 7: CONCLUSIONS
# ==================================================

with tab7:

    st.header("Conclusions")

    lin_c = get_linear_results(CLEAN_PATH)
    logit_c = get_logistic_results(CLEAN_PATH)
    knn_c = get_knn_results(CLEAN_PATH)
    hc_c = get_clustering_results(CLEAN_PATH)

    # ==========================================
    # TAKEAWAY 1: MODEL PERFORMANCE
    # ==========================================

    st.subheader("1. How Well the Models Predicted Sleep")

    st.markdown(
        "Most of our models did not perform very well when looking at the "
        "test metrics of adjusted R2, RMSE, accuracy, log loss, and macro F1 "
        "due to an inability to consistently predict beyond the most "
        "common sleep hours and sleep quality scores."
    )

    # Each classifier's test results next to always guessing the most
    # common group
    perf = pd.DataFrame([
        {"model": "Model 2: Logistic (Sleep Hours, Lasso)",
         **{f"model_{k}": v for k, v in logit_c["hours"]["lasso"]["test"].items()},
         **{f"base_{k}": v for k, v in logit_c["hours"]["lasso"]["baseline_test"].items()}},
        {"model": "Model 3: Logistic (Sleep Score, No Reg.)",
         **{f"model_{k}": v for k, v in logit_c["quality"]["unreg"]["test"].items()},
         **{f"base_{k}": v for k, v in logit_c["quality"]["unreg"]["baseline_test"].items()}},
        {"model": "Model 3: Logistic (Sleep Score, Lasso)",
         **{f"model_{k}": v for k, v in logit_c["quality"]["lasso"]["test"].items()},
         **{f"base_{k}": v for k, v in logit_c["quality"]["lasso"]["baseline_test"].items()}},
        {"model": "Model 4: KNN (Sleep Score)",
         "model_accuracy": knn_c["test_accuracy"],
         "base_accuracy": knn_c["baseline_accuracy"]},
    ])

    def dumbbell(metric, title, axis_title):
        rows = perf.dropna(subset=[f"model_{metric}"]).iloc[::-1]
        fig = go.Figure()
        for _, r in rows.iterrows():
            fig.add_trace(go.Scatter(
                x=[r[f"base_{metric}"], r[f"model_{metric}"]],
                y=[r["model"], r["model"]],
                mode="lines",
                line=dict(color="#CBD5E1", width=4),
                showlegend=False,
                hoverinfo="skip"
            ))
        fig.add_trace(go.Scatter(
            x=rows[f"base_{metric}"], y=rows["model"],
            mode="markers", name="Always guessing the most common group",
            marker=dict(color="#94A3B8", size=13)
        ))
        fig.add_trace(go.Scatter(
            x=rows[f"model_{metric}"], y=rows["model"],
            mode="markers+text", name="Model",
            marker=dict(color="#4477AA", size=13),
            text=rows[f"model_{metric}"].map("{:.0%}".format if metric == "accuracy"
                                              else "{:.2f}".format),
            textposition="top center",
            cliponaxis=False
        ))
        # Extra room above the top row so its label isn't cut off
        fig.update_yaxes(range=[-0.5, len(rows) - 0.2])
        if metric == "accuracy":
            fig.update_xaxes(tickformat=".0%", range=[0, 1])
        else:
            top_value = rows[[f"base_{metric}", f"model_{metric}"]].max().max()
            fig.update_xaxes(range=[0, top_value * 1.25])
        fig.update_layout(
            **CHART_LAYOUT,
            height=380,
            title=title,
            xaxis_title=axis_title,
            legend=dict(orientation="h", y=-0.25)
        )
        return fig

    perf_left, perf_right = st.columns(2, gap="medium")

    with perf_left:
        st.plotly_chart(
            dumbbell("log_loss", "Log Loss vs. Guessing", "Test Log Loss (lower is better)"),
            width="stretch", theme=None
        )

    with perf_right:
        st.plotly_chart(
            dumbbell("macro_f1", "Macro F1 vs. Guessing", "Macro F1 (higher is better)"),
            width="stretch", theme=None
        )

    st.caption(
        "Grey dots: always guessing the most common sleep group. Blue dots: "
        "each model. Most blue dots sit on or near the grey ones. Model 1 "
        "(linear regression) explains only about "
        f"{adjusted_r2(lin_c)[1]['test']:.0%} of the variation in sleep hours "
        f"(test adjusted R² with Lasso), with a typical error of "
        f"{lin_c['lasso']['test']['rmse']:.2f} hours."
    )

    st.divider()

    # ==========================================
    # TAKEAWAY 2: BEDTIME SCREEN TIME
    # ==========================================

    st.subheader("2. Bedtime Screen Time Stood Out Across Models")

    # Headline number from each model (used in the bullets and the cards)
    profile_c = hc_c["profile"]
    bedtime_gap = (profile_c.loc["bedtime_screen_time_minutes", 2]
                   - profile_c.loc["bedtime_screen_time_minutes", 1])
    sleep_gap = (hc_c["outcome_means"].loc[2, "sleep_hours_per_night"]
                 - hc_c["outcome_means"].loc[1, "sleep_hours_per_night"])
    lin_coef = lin_c["lasso"]["coefs"].set_index("feature").loc[
        "Bedtime Screen Time Minutes", "coef"]
    hours_coef = logit_c["hours"]["lasso"]["coefs"].loc[
        "Bedtime Screen Time Minutes", "Under 6.5 hrs"]
    quality_coef = logit_c["quality"]["lasso"]["coefs"].loc[
        "Bedtime Screen Time Minutes", "Best (5)"]
    hours_model = {"OvR": "One-vs.-Rest", "Multinomial": "Multinomial"}[
        logit_c["hours"]["lasso"]["chosen"]]
    quality_model = {"OvR": "One-vs.-Rest", "Multinomial": "Multinomial"}[
        logit_c["quality"]["lasso"]["chosen"]]

    st.markdown(
        "Bedtime screen time was consistently used to predict shorter sleep "
        "and lower quality sleep:\n"
        f"- **Model 1:** Dominant Predictor ({lin_coef:.3f}) in the Linear "
        "Regression predicting Sleep Hours\n"
        f"- **Model 2:** Dominant Predictor ({hours_coef:.2f} log-odds) in the "
        f"less than 6.5 hours of sleep bin for {hours_model} Regression with "
        "Lasso predicting Sleep Hours\n"
        f"- **Model 3:** Dominant Predictor ({quality_coef:.2f} log-odds) for the best "
        f"sleep quality for {quality_model} Regression with Lasso predicting "
        "Sleep Quality\n"
        f"- **Model 5:** Hierarchical Clustering had a {bedtime_gap:.0f}-minute "
        "increase in average bedtime screen time minutes for the group with an "
        f"average of {abs(sleep_gap):.2f} less hours of sleep/night"
    )

    # Cards follow the model tab order: Model 1, 2, 3, then 5
    e3, e2, e4, e1 = st.columns(4)
    e1.metric("Model 5: Clustering", f"+{bedtime_gap:.0f} min",
              delta=f"{sleep_gap:.2f} hrs of sleep / night", delta_color="normal",
              help="Bedtime screen time gap between clusters, and the sleep gap.",
              border=True)
    e2.metric(f"Model 2: Sleep Hours ({logit_c['hours']['lasso']['chosen']}, Lasso)",
              f"{hours_coef:+.2f}",
              help="Log-odds for the under 6.5 hours of sleep group.",
              border=True)
    e3.metric("Model 1: Linear Regression", f"{lin_coef:+.3f}",
              help="Change in sleep hours per standard deviation of bedtime "
                   "screen time (Lasso).",
              border=True)
    e4.metric(f"Model 3: Sleep Score ({logit_c['quality']['lasso']['chosen']}, Lasso)",
              f"{quality_coef:+.2f}",
              help="Log-odds for the best sleep quality group (score of 5).",
              border=True)

    # Visual: each model's 5 strongest predictors, bedtime screen time in blue
    st.markdown("##### Top 5 Predictors in Each Model")

    top5_specs = [
        ("Model 1: Linear (sleep hours)",
         lin_c["lasso"]["coefs"].set_index("feature")["coef"],
         "Change in sleep hours"),
        ("Model 2: Sleep Hours (under 6.5 hrs)",
         logit_c["hours"]["lasso"]["coefs"]["Under 6.5 hrs"],
         "Log-odds"),
        ("Model 3: Sleep Score (Best group)",
         logit_c["quality"]["lasso"]["coefs"]["Best (5)"],
         "Log-odds"),
    ]

    top5_cols = st.columns(3, gap="medium")

    for col, (title, values, axis_title) in zip(top5_cols, top5_specs):
        top5 = values.reindex(values.abs().sort_values(ascending=False).index).head(5)
        top5 = top5.iloc[::-1]   # strongest at the top
        is_bedtime = top5.index == "Bedtime Screen Time Minutes"

        fig_top = go.Figure(go.Bar(
            x=top5.values,
            y=top5.index,
            orientation="h",
            marker_color=["#4477AA" if b else "#CBD5E1" for b in is_bedtime],
            text=[f"{v:+.2f}" for v in top5.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"
        ))
        fig_top.add_vline(x=0, line_color="#94A3B8", line_width=1)
        span = float(top5.abs().max()) * 1.9   # room for labels on both sides
        fig_top.update_xaxes(range=[-span, span], title=axis_title)
        fig_top.update_layout(
            **{k: v for k, v in CHART_LAYOUT.items() if k != "margin"},
            margin=dict(l=10, r=20, t=60, b=40),
            height=330,
            title=dict(text=title, font_size=14)
        )
        with col:
            st.plotly_chart(fig_top, width="stretch", theme=None)

    st.caption(
        "Bars show each predictor's Lasso coefficient; bedtime screen time is "
        "in blue. Numeric predictors are standardized, so coefficients are "
        "per one standard deviation. **Model 1:** negative means less sleep. "
        "**Model 2:** positive means more likely to sleep under 6.5 hours. "
        "**Model 3:** negative means less likely to have the best sleep "
        "quality."
    )

    # Cluster gap chart, centered below
    _, rank_right, _ = st.columns([1, 3, 1])

    with rank_right:

        means = pd.DataFrame({
            "cluster": [f"Cluster {c}" for c in [1, 2]],
            "bedtime": [profile_c.loc["bedtime_screen_time_minutes", c] for c in [1, 2]],
            "sleep": [hc_c["outcome_means"].loc[c, "sleep_hours_per_night"] for c in [1, 2]],
        })

        from plotly.subplots import make_subplots
        fig_gap = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Bedtime Screen Time (min)", "Sleep per Night (hrs)")
        )
        colors = [CLUSTER_COLORS[1], CLUSTER_COLORS[2]]
        fig_gap.add_trace(go.Bar(
            x=means["cluster"], y=means["bedtime"], marker_color=colors,
            text=means["bedtime"].map("{:.0f}".format), textposition="outside",
            showlegend=False
        ), row=1, col=1)
        fig_gap.add_trace(go.Bar(
            x=means["cluster"], y=means["sleep"], marker_color=colors,
            text=means["sleep"].map("{:.2f}".format), textposition="outside",
            showlegend=False
        ), row=1, col=2)
        fig_gap.update_yaxes(range=[0, means["bedtime"].max() * 1.2], row=1, col=1)
        fig_gap.update_yaxes(range=[0, means["sleep"].max() * 1.2], row=1, col=2)
        fig_gap.update_layout(
            **CHART_LAYOUT,
            height=380,
            title="Model 5: More Screen Time, Less Sleep"
        )
        st.plotly_chart(fig_gap, width="stretch", theme=None)
        st.caption(
            "Cluster 2 has heavier bedtime phone use. Sleep was not used to "
            "build the clusters."
        )
