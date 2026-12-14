"""Grocery Replenishment Optimiser: Streamlit app.

Run locally from the repo root:   streamlit run app/app.py
Reads only small committed files in docs/ (no raw data, no Snowflake), so it also
runs on Streamlit Community Cloud.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DOCS = Path(__file__).resolve().parents[1] / "docs"
CURVES = DOCS / "app_data" / "policy_curves.csv"

# Validated categorical slots 1-3 (pass all-pairs CVD checks); text in neutral inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

LGBM, NB, CURRENT = "LightGBM quantile", "LightGBM Tweedie-NB", "Current rule (k x last week)"

st.set_page_config(page_title="Grocery Replenishment Optimiser", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load_curves() -> pd.DataFrame:
    return pd.read_csv(CURVES)


def with_costs(df: pd.DataFrame, margin: float, goodwill: float, salvage: float) -> pd.DataFrame:
    df = df.copy()
    df["waste_cost"] = df["leftover_value"] * (1 - margin) * (1 - salvage)
    df["stockout_cost"] = df["short_value"] * (margin + goodwill)
    df["total_cost"] = df["waste_cost"] + df["stockout_cost"]
    df["fill_rate"] = df["sold_units"] / df["demand_units"]
    df["stockout_week_share"] = df["stockout_weeks"] / df["item_weeks"]
    df["waste_share"] = df["leftover_units"] / df["ordered_units"].clip(lower=1)
    return df


def at_setting(df: pd.DataFrame, policy: str, setting: float) -> pd.Series:
    part = df[df["policy"] == policy]
    return part.iloc[(part["setting"] - setting).abs().argmin()]


def money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def style(fig: go.Figure, x_title: str, y_title: str, y_pct: bool = False, x_pct: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=420, margin=dict(l=10, r=10, t=10, b=10),
        font=dict(color=INK_2, size=13), hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK)),
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False, tickformat=".0%" if x_pct else None)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, tickformat=".0%" if y_pct else None)
    return fig


# ------------------------------------------------------------------ sidebar
if not CURVES.exists():
    st.error("docs/app_data/policy_curves.csv not found. Run `python -m modelling.export_app_data` first.")
    st.stop()

curves = load_curves()
stores = ["All stores"] + sorted(s for s in curves["store"].unique() if s != "All stores")

with st.sidebar:
    st.header("Scenario")
    store = st.selectbox("Store", stores)
    st.subheader("Cost assumptions")
    margin = st.slider("Gross margin (% of price)", 10, 60, 30, 5) / 100
    goodwill = st.slider("Goodwill cost of a lost sale (% of price)", 0, 400, 50, 25,
                         help="Extra cost of an empty shelf beyond lost margin: the customer may shop elsewhere.") / 100
    salvage = st.slider("Salvage value of unsold stock (% of cost)", 0, 50, 0, 5,
                        help="0% = perishable, written off. Higher = markdowns or donations recover some cost.") / 100
    cu, co = margin + goodwill, (1 - margin) * (1 - salvage)
    cr = cu / (cu + co)
    st.metric("Critical ratio (order this quantile)", f"{cr:.3f}")
    st.caption(f"Running out costs {cu:.2f} and a leftover costs {co:.2f} per $1 of price. "
               "Base case (project charter): margin 30%, goodwill 50%, salvage 0%.")
    show_nb = st.checkbox("Also show Tweedie-NB model", value=False)

# ------------------------------------------------------------------ numbers
df = with_costs(curves[curves["store"] == store], margin, goodwill, salvage)
cur_rows = df[df["policy"] == CURRENT]
current = at_setting(df, CURRENT, 1.0)
best_k = cur_rows.loc[cur_rows["total_cost"].idxmin()]
lgbm = at_setting(df, LGBM, cr)
nb = at_setting(df, NB, cr)

n_stores = curves["store"].nunique() - 1 if store == "All stores" else 1
weeks = int(df["weeks_evaluated"].iloc[0])
saving = 1 - lgbm["total_cost"] / current["total_cost"]
saving_vs_best = 1 - lgbm["total_cost"] / best_k["total_cost"]
per_store_year = (current["total_cost"] - lgbm["total_cost"]) / n_stores * 52 / weeks

# ------------------------------------------------------------------ page
st.title("Grocery Replenishment Optimiser")
st.markdown(
    "How many units of each perishable item should each store order every week? "
    "This compares the store's **current rule** (order last week's sales) with a **LightGBM range forecast "
    "plus a newsvendor ordering rule**, across 8,230 item-store series and 24 weeks of walk-forward backtests."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Stockout + waste cost saving", f"{saving:.1%}",
          f"{saving_vs_best:+.1%} vs best-tuned current rule", delta_color="off")
k2.metric("Saving per store per year", money(per_store_year), f"annualised from {weeks} weeks", delta_color="off")
k3.metric("Fill rate (demand served)", f"{lgbm['fill_rate']:.1%}",
          f"{(lgbm['fill_rate'] - current['fill_rate']) * 100:+.1f} pts vs current")
k4.metric("Share of stock wasted", f"{lgbm['waste_share']:.1%}",
          f"{(lgbm['waste_share'] - current['waste_share']) * 100:+.1f} pts vs current", delta_color="inverse")

st.caption("Costs include a notional goodwill penalty, so they are not the same as profit. "
           "Observed sales stand in for demand: weeks that sold out under-record true demand for every policy.")

left, right = st.columns(2)

# Chart 1: availability vs waste frontier
with left:
    st.subheader("More availability for the same waste")
    fig = go.Figure()
    series = [(LGBM, BLUE, "Order quantile %{customdata:.2f}")]
    if show_nb:
        series.append((NB, AQUA, "Order quantile %{customdata:.2f}"))
    series.append((CURRENT, ORANGE, "Order %{customdata:.2f} x last week"))
    for name, colour, setting_label in series:
        part = df[df["policy"] == name].sort_values("setting")
        if name == CURRENT:
            part = part[part["setting"].between(0.5, 2.0)]
        fig.add_trace(go.Scatter(
            x=part["waste_share"], y=part["fill_rate"], mode="lines", name=name.replace(" (k x last week)", ""),
            line=dict(color=colour, width=2), customdata=part["setting"],
            hovertemplate=f"{setting_label}<br>Fill rate %{{y:.1%}}<br>Waste %{{x:.1%}}<extra>{name}</extra>",
        ))
    for point, colour, label, symbol in [
        (lgbm, BLUE, f"LightGBM at q={cr:.2f}", "circle"),
        (current, ORANGE, "Current rule today", "circle"),
        (best_k, ORANGE, f"Best-tuned current (x{best_k['setting']:.2f})", "circle-open"),
    ]:
        fig.add_trace(go.Scatter(
            x=[point["waste_share"]], y=[point["fill_rate"]], mode="markers+text", showlegend=False,
            marker=dict(color=colour, size=11, symbol=symbol, line=dict(color="white", width=2)),
            text=[label], textposition="middle right", textfont=dict(color=INK, size=12),
            hovertemplate=f"{label}<br>Fill rate %{{y:.1%}}<br>Waste %{{x:.1%}}<extra></extra>",
        ))
    st.plotly_chart(style(fig, "Share of ordered stock wasted", "Fill rate (share of demand served)",
                          y_pct=True, x_pct=True), width="stretch")
    st.caption("Each line traces every setting of a policy. Up and to the left is better. "
               "The LightGBM line sits above the current rule: more demand served at any level of waste.")

# Chart 2: cost by service target
with right:
    st.subheader("Total cost by how cautiously you order")
    part = df[df["policy"] == LGBM].sort_values("setting")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=part["setting"], y=part["total_cost"], mode="lines", name="LightGBM, ordering at quantile q",
        line=dict(color=BLUE, width=2),
        hovertemplate="Quantile %{x:.2f}<br>Total cost $%{y:,.0f}<extra></extra>",
    ))
    fig2.add_hline(y=current["total_cost"], line=dict(color=ORANGE, width=2, dash="dash"))
    fig2.add_annotation(x=0.3, y=current["total_cost"], yshift=-14, showarrow=False,
                        text=f"Current rule {money(current['total_cost'])}", font=dict(color=INK, size=12))
    fig2.add_vline(x=cr, line=dict(color=INK_2, width=1, dash="dot"),
                   annotation_text=f"Critical ratio {cr:.2f}", annotation_position="top right",
                   annotation_font_color=INK)
    fig2.add_trace(go.Scatter(
        x=[lgbm["setting"]], y=[lgbm["total_cost"]], mode="markers", showlegend=False,
        marker=dict(color=BLUE, size=11, line=dict(color="white", width=2)),
        hovertemplate="Chosen order level<br>Quantile %{x:.2f}<br>Total cost $%{y:,.0f}<extra></extra>",
    ))
    fig2 = style(fig2, "Order quantile q (higher = more cautious)", "Total stockout + waste cost ($)")
    low, ref = part["total_cost"].min(), current["total_cost"]
    fig2.update_yaxes(tickprefix="$", tickformat=",.0f", range=[low * 0.9, max(ref * 1.5, low * 1.3)])
    st.plotly_chart(fig2, width="stretch")
    st.caption("The newsvendor rule orders at the critical ratio, which sits at the bottom of the cost curve. "
               "Move the goodwill slider to see the best order level shift.")

# Policy table
st.subheader("Policy comparison at these assumptions")
table_rows = [("Current rule: order last week's sales", current),
              (f"Current rule, best multiplier (x{best_k['setting']:.2f})", best_k),
              (f"LightGBM quantile at critical ratio ({cr:.2f})", lgbm)]
if show_nb:
    table_rows.append((f"LightGBM Tweedie-NB at critical ratio ({cr:.2f})", nb))
table = pd.DataFrame({
    "Policy": [n for n, _ in table_rows],
    "Total cost": [money(r["total_cost"]) for _, r in table_rows],
    "Saving vs current": [f"{1 - r['total_cost'] / current['total_cost']:.1%}" for _, r in table_rows],
    "Fill rate": [f"{r['fill_rate']:.1%}" for _, r in table_rows],
    "Item-weeks with a stockout": [f"{r['stockout_week_share']:.1%}" for _, r in table_rows],
    "Stock wasted": [f"{r['waste_share']:.1%}" for _, r in table_rows],
})
st.dataframe(table, hide_index=True, width="stretch")

# ------------------------------------------------------------------ evidence
with st.expander("Evidence: forecast accuracy and the one-time holdout"):
    acc_path, hold_path = DOCS / "results" / "phase5_comparison.csv", DOCS / "results" / "phase6_holdout.csv"
    if acc_path.exists():
        acc = pd.read_csv(acc_path, index_col=0)
        st.markdown("**Forecast accuracy, 6 walk-forward folds** (lower scaled pinball is better; "
                    "80% coverage should be near 0.80)")
        st.dataframe(acc[["scaled_pinball", "coverage_80", "coverage_90", "mae_median"]].round(3),
                     width="stretch")
    if hold_path.exists():
        hold = pd.read_csv(hold_path, index_col=0)
        st.markdown("**Holdout, 9 Nov to 6 Dec 2015**: scored once, after the base case and policy were frozen "
                    "(base-case costs)")
        show = hold[["total_cost", "fill_rate", "stockout_week_share", "waste_share", "saving_vs_current"]].copy()
        show["total_cost"] = show["total_cost"].map(money)
        for c in ["fill_rate", "stockout_week_share", "waste_share", "saving_vs_current"]:
            show[c] = show[c].map("{:.1%}".format)
        st.dataframe(show, width="stretch")

with st.expander("How it works"):
    st.markdown("""
1. **Data platform:** M5 (Walmart) daily sales loaded into Snowflake with row-count and checksum reconciliation,
   modelled in dbt as a star schema with 50+ data tests and a unit test, and mirrored to DuckDB.
2. **Forecast:** one global LightGBM model per quantile predicts a *range* for next week's demand per item-store,
   using only information available when the order is placed (leakage-tested).
3. **Decision:** the newsvendor rule orders the quantile where the cost of running out balances the cost of
   waste: the critical ratio Cu / (Cu + Co).
4. **Validation:** 6 walk-forward folds of 4 weeks, plus a holdout scored exactly once.

**Limitations:** sales are a proxy for demand; costs are assumptions (explore them with the sliders);
M5 is US Walmart data used as an open benchmark.
""")
