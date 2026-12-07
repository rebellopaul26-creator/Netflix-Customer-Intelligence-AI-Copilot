"""Netflix Customer Intelligence & AI Analytics Copilot — Streamlit Application."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import ARTIFACTS_DIR, CHART_PALETTE, NETFLIX_RED, WAREHOUSE_PATH
from src.copilot.explainability import explain_customer_prediction, simulate_what_if
from src.copilot.llm_client import is_llm_available
from src.copilot.orchestrator import MODES, run_copilot_query
from src.copilot.rag_engine import SupportRAGIndex, query_support_intelligence
from src.copilot.recommendations import summarize_retention_portfolio
from src.copilot.reports import generate_business_report
from src.copilot.root_cause import run_root_cause_analysis
from src.data.generate_data import generate_netflix_dataset
from src.data.warehouse import (
    build_warehouse,
    get_warehouse_schema,
    load_curated_queries,
    run_read_only_query,
)
from src.ml.pipeline import run_ml_pipeline

st.set_page_config(
    page_title="Netflix Customer Intelligence & AI Copilot",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .kpi-card {
        background: linear-gradient(145deg, #18181b, #1f1f25);
        border: 1px solid #2e2e38;
        border-left: 4px solid #E50914;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .kpi-label { font-size: 0.78rem; color: #a1a1aa; text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-value { font-size: 1.65rem; font-weight: 700; color: #fafafa; margin-top: 4px; }
    .kpi-sub { font-size: 0.80rem; color: #d4d4d8; margin-top: 2px; }
    .badge-red {
        background-color: #E50914; color: white; padding: 2px 9px;
        border-radius: 999px; font-size: 0.75rem; font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ensure_artifacts_ready() -> None:
    """Build dataset, DuckDB warehouse, and ML artifacts automatically if missing."""
    metrics_file = ARTIFACTS_DIR / "metrics.json"
    if not WAREHOUSE_PATH.exists() or not metrics_file.exists():
        with st.spinner("Initializing Netflix data warehouse and ML models (first run)..."):
            generate_netflix_dataset(n_customers=5000, seed=42)
            build_warehouse()
            run_ml_pipeline()


@st.cache_data(show_spinner=False)
def load_intelligence_df() -> pd.DataFrame:
    return run_read_only_query("SELECT * FROM mart_customer_intelligence", limit=10000)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_rag_index() -> SupportRAGIndex:
    return SupportRAGIndex()


def _plotly_dark_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(24,24,27,0.65)",
        height=height,
        margin=dict(l=20, r=20, t=42, b=20),
    )
    return fig


def render_executive_overview(df: pd.DataFrame, metrics: dict, api_key: str | None) -> None:
    st.title("Netflix Customer Intelligence & Retention Command Center")
    st.caption("End-to-end subscription analytics powered by DuckDB marts, predictive ML, and Generative AI.")

    active_df = df[df["status"] == "Active"]
    active_mrr = float(active_df["monthly_price"].sum())
    churn_rate = float(df["churned"].mean() * 100.0)
    avg_ltv = float(df["expected_ltv"].mean())
    ret_summary = summarize_retention_portfolio(df)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _kpi_card("Active Subscribers", f"{len(active_df):,}", f"of {len(df):,} total accounts")
    with c2:
        _kpi_card("Active MRR", f"${active_mrr:,.0f}", f"ARPU ${df['monthly_price'].mean():.2f}/mo")
    with c3:
        _kpi_card("30-Day Churn Rate", f"{churn_rate:.2f}%", f"{int(df['churned'].sum()):,} churned")
    with c4:
        _kpi_card("Avg Expected LTV", f"${avg_ltv:,.2f}", f"Portfolio ${df['expected_ltv'].sum():,.0f}")
    with c5:
        _kpi_card(
            "Projected Saved LTV",
            f"${ret_summary['total_projected_saved_ltv']:,.0f}",
            f"{ret_summary['at_risk_count']:,} High/Critical risk",
        )

    col_left, col_right = st.columns(2)

    with col_left:
        plan_df = run_read_only_query("SELECT * FROM mart_plan_economics")
        fig_plan = px.bar(
            plan_df,
            x="plan_tier",
            y="active_mrr",
            color="churn_rate_pct",
            text="active_subscribers",
            color_continuous_scale=["#10B981", "#F59E0B", "#E50914"],
            title="Active MRR & Churn Rate by Plan Tier",
            labels={"plan_tier": "Plan Tier", "active_mrr": "Active MRR ($)", "churn_rate_pct": "Churn %"},
        )
        st.plotly_chart(_plotly_dark_layout(fig_plan), width="stretch")

    with col_right:
        cohort_df = run_read_only_query("SELECT * FROM mart_cohort_retention")
        fig_cohort = px.line(
            cohort_df,
            x="signup_cohort",
            y="retention_rate_pct",
            markers=True,
            title="Signup Cohort Retention Rate (%)",
            labels={"signup_cohort": "Signup Cohort", "retention_rate_pct": "Retention Rate (%)"},
        )
        fig_cohort.update_traces(line_color=NETFLIX_RED, line_width=2.5)
        st.plotly_chart(_plotly_dark_layout(fig_cohort), width="stretch")

    col_c1, col_c2 = st.columns([1.2, 1.0])
    with col_c1:
        country_df = run_read_only_query("SELECT * FROM mart_country_performance")
        fig_country = px.bar(
            country_df,
            x="country",
            y="active_mrr",
            color="churn_rate_pct",
            color_continuous_scale=["#10B981", "#F59E0B", "#E50914"],
            title="Regional Active MRR & Churn Rate",
        )
        st.plotly_chart(_plotly_dark_layout(fig_country, height=340), width="stretch")

    with col_c2:
        st.subheader("Automated Business Report")
        st.write("Synthesize DuckDB marts, ML scores, support drivers, and ROI-ranked retention actions.")
        if st.button("Generate Executive Business Report", type="primary"):
            with st.spinner("Compiling executive brief..."):
                rep = generate_business_report(api_key=api_key)
                st.session_state["latest_report_md"] = rep["markdown"]

        if "latest_report_md" in st.session_state:
            st.download_button(
                "Download Report (.md)",
                data=st.session_state["latest_report_md"],
                file_name="netflix_executive_report.md",
                mime="text/markdown",
            )
            with st.expander("Preview Executive Report", expanded=True):
                st.markdown(st.session_state["latest_report_md"])


def render_sql_warehouse() -> None:
    st.title("SQL Analytics & DuckDB Warehouse Explorer")
    st.caption("Query relational tables (`customers`, `subscriptions`, `watch_activity`, `billing_events`, `support_tickets`) and analytical views (`mart_*`).")

    curated = load_curated_queries()
    selected_name = st.selectbox("Load Curated SQL Mart / Query", ["Custom Query"] + list(curated.keys()))
    default_sql = (
        curated[selected_name]
        if selected_name != "Custom Query"
        else "SELECT plan_tier, risk_tier, COUNT(*) AS subscribers, ROUND(AVG(expected_ltv), 2) AS avg_ltv\nFROM mart_customer_intelligence\nGROUP BY plan_tier, risk_tier\nORDER BY plan_tier, subscribers DESC"
    )

    sql_input = st.text_area("Read-Only DuckDB SQL Editor", value=default_sql, height=160)
    run_btn = st.button("Run SQL Query", type="primary")

    if run_btn or selected_name != "Custom Query":
        try:
            res_df = run_read_only_query(sql_input, limit=500)
            st.success(f"Returned {len(res_df):,} row(s).")
            st.dataframe(res_df, width="stretch", hide_index=True)

            num_cols = [c for c in res_df.columns if pd.api.types.is_numeric_dtype(res_df[c])]
            cat_cols = [c for c in res_df.columns if not pd.api.types.is_numeric_dtype(res_df[c])]
            if cat_cols and num_cols and len(res_df) <= 50:
                fig = px.bar(res_df, x=cat_cols[0], y=num_cols[0], title=f"{num_cols[0]} by {cat_cols[0]}")
                fig.update_traces(marker_color=NETFLIX_RED)
                st.plotly_chart(_plotly_dark_layout(fig, height=340), width="stretch")
        except Exception as exc:
            st.error(f"SQL Error: {exc}")

    with st.expander("Warehouse Schema Browser"):
        schema = get_warehouse_schema()
        for obj_name, cols in schema.items():
            st.markdown(f"**{obj_name}**")
            st.dataframe(pd.DataFrame(cols), width="stretch", hide_index=True)


def render_churn_and_explainability(df: pd.DataFrame, metrics: dict, api_key: str | None) -> None:
    st.title("Churn Prediction, Explainability & What-If Simulator")
    st.caption(f"Winning Model: **{metrics['best_churn_model']}** (Stratified Holdout n={metrics['test_size']:,}, Positive Rate={metrics['positive_rate']:.1%})")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model Leaderboard")
        lb_df = pd.DataFrame(metrics["churn_leaderboard"])
        st.dataframe(lb_df, width="stretch", hide_index=True)

        fig_roc = go.Figure()
        for idx, (m_name, pts) in enumerate(metrics["roc_curves"].items()):
            fig_roc.add_trace(
                go.Scatter(
                    x=pts["fpr"],
                    y=pts["tpr"],
                    mode="lines",
                    name=m_name,
                    line=dict(color=CHART_PALETTE[idx % len(CHART_PALETTE)], width=2.4),
                )
            )
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#71717a")))
        fig_roc.update_layout(title="Holdout ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(_plotly_dark_layout(fig_roc, height=340), width="stretch")

    with col2:
        st.subheader("Global Permutation Feature Importance")
        imp_df = pd.DataFrame(metrics["feature_importance"]).head(12).sort_values("importance", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="importance",
            y="feature",
            orientation="h",
            title="Top 12 Churn Predictors (ROC-AUC Drop)",
        )
        fig_imp.update_traces(marker_color=NETFLIX_RED)
        st.plotly_chart(_plotly_dark_layout(fig_imp, height=430), width="stretch")

    st.divider()
    st.subheader("Individual Subscriber Prediction Explanation & What-If Simulator")

    top_risk = df.sort_values("churn_probability", ascending=False).head(60)
    selected_cid = st.selectbox(
        "Select Subscriber ID (sorted by highest churn risk)",
        options=top_risk["customer_id"].tolist(),
        format_func=lambda cid: (
            f"{cid} — {top_risk.loc[top_risk['customer_id'] == cid, 'plan_tier'].iloc[0]} | "
            f"Risk: {top_risk.loc[top_risk['customer_id'] == cid, 'churn_probability'].iloc[0]:.1%} | "
            f"LTV: ${top_risk.loc[top_risk['customer_id'] == cid, 'expected_ltv'].iloc[0]:.0f}"
        ),
    )

    exp = explain_customer_prediction(selected_cid, api_key=api_key)
    st.markdown(exp["narrative"])

    ex_left, ex_right = st.columns([1.2, 1.0])
    with ex_left:
        contrib_df = pd.DataFrame(exp["contributions"]).sort_values("risk_contribution_pct", ascending=True)
        if not contrib_df.empty:
            fig_c = px.bar(
                contrib_df,
                x="risk_contribution_pct",
                y="display_name",
                color="direction",
                orientation="h",
                color_discrete_map={"Increases Risk": "#E50914", "Reduces Risk": "#10B981"},
                title=f"Local Feature Risk Contributions for {selected_cid} (pts)",
            )
            st.plotly_chart(_plotly_dark_layout(fig_c, height=370), width="stretch")

    with ex_right:
        st.markdown("**Counterfactual Scenarios**")
        st.dataframe(pd.DataFrame(exp["counterfactuals"]), width="stretch", hide_index=True)

        st.markdown("**Interactive What-If Simulator**")
        prof = exp["profile"]
        w1, w2 = st.columns(2)
        with w1:
            sim_hours = st.slider("Watch Hours (30d)", 0.0, 80.0, float(prof["watch_hours_30d"]), 1.0)
            sim_days = st.slider("Days Since Last Watch", 0, 45, int(prof["days_since_last_watch"]), 1)
        with w2:
            sim_pay_fail = st.slider("Payment Failures (90d)", 0, 3, int(prof["payment_failures_90d"]), 1)
            sim_plan = st.selectbox(
                "Plan Tier",
                ["Standard with Ads", "Standard", "Premium"],
                index=["Standard with Ads", "Standard", "Premium"].index(prof["plan_tier"]),
            )
        sim_res = simulate_what_if(
            prof,
            {
                "watch_hours_30d": sim_hours,
                "days_since_last_watch": sim_days,
                "payment_failures_90d": sim_pay_fail,
                "plan_tier": sim_plan,
            },
        )
        delta_prob = (sim_res["churn_probability"] - exp["churn_probability"]) * 100.0
        st.metric(
            "Simulated Churn Probability",
            f"{sim_res['churn_probability']:.1%} ({sim_res['risk_tier']})",
            delta=f"{delta_prob:+.1f} pts vs current",
            delta_color="inverse",
        )
        st.metric("Simulated Expected LTV", f"${sim_res['expected_ltv']:,.2f}")


def render_segmentation_and_clv(df: pd.DataFrame, metrics: dict) -> None:
    st.title("Customer Segmentation & Lifetime Value (CLV)")
    seg_meta = metrics["segmentation"]
    clv_meta = metrics["clv"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Clustering Silhouette", f"{seg_meta['silhouette_score']:.3f}", "5 behavioral personas")
    with c2:
        _kpi_card("Avg 12-Month CLV", f"${clv_meta['avg_clv_12m']:,.2f}", "Survival-discounted margin")
    with c3:
        _kpi_card("Avg 24-Month CLV", f"${clv_meta['avg_clv_24m']:,.2f}", "Horizon retention adjusted")
    with c4:
        _kpi_card("LTV Driver Model R²", f"{clv_meta['ltv_model_r2']:.3f}", f"MAE ${clv_meta['ltv_model_mae']:.2f}")

    scored_parquet = pd.read_parquet(ARTIFACTS_DIR / "scored_customers.parquet")
    sample_pca = scored_parquet.sample(min(1800, len(scored_parquet)), random_state=42)

    col_a, col_b = st.columns([1.15, 1.0])
    with col_a:
        fig_pca = px.scatter(
            sample_pca,
            x="pca_1",
            y="pca_2",
            color="segment_name",
            hover_data=["customer_id", "churn_probability", "expected_ltv"],
            color_discrete_sequence=CHART_PALETTE,
            title="PCA Projection of Behavioral Customer Segments",
        )
        st.plotly_chart(_plotly_dark_layout(fig_pca, height=400), width="stretch")

    with col_b:
        fig_clv = px.box(
            df,
            x="segment_name",
            y="expected_ltv",
            color="segment_name",
            color_discrete_sequence=CHART_PALETTE,
            title="Expected LTV Distribution by Customer Segment",
        )
        fig_clv.update_layout(showlegend=False)
        st.plotly_chart(_plotly_dark_layout(fig_clv, height=400), width="stretch")

    st.subheader("Segment Profiles & Unit Economics")
    prof_df = pd.DataFrame(seg_meta["segment_profiles"])
    st.dataframe(prof_df, width="stretch", hide_index=True)

    st.subheader("Top LTV Drivers (Ridge Attribution)")
    ltv_drv_df = pd.DataFrame(clv_meta["ltv_drivers"]).sort_values("ltv_impact", ascending=True)
    fig_drv = px.bar(
        ltv_drv_df,
        x="ltv_impact",
        y="feature",
        orientation="h",
        title="Feature Impact on Expected LTV ($)",
    )
    fig_drv.update_traces(marker_color="#10B981")
    st.plotly_chart(_plotly_dark_layout(fig_drv, height=380), width="stretch")


def render_support_rag(api_key: str | None) -> None:
    st.title("Support Intelligence & Retention Playbook RAG")
    st.caption("Semantic TF-IDF retrieval over support tickets and Netflix retention playbooks joined with DuckDB churn telemetry.")

    drivers_df = run_read_only_query("SELECT * FROM mart_support_drivers")
    c1, c2 = st.columns(2)
    with c1:
        fig_t = px.bar(
            drivers_df,
            x="category",
            y="total_tickets",
            color="subscriber_churn_rate_pct",
            color_continuous_scale=["#10B981", "#F59E0B", "#E50914"],
            title="Support Volume & Subscriber Churn Rate by Category",
        )
        st.plotly_chart(_plotly_dark_layout(fig_t, height=340), width="stretch")
    with c2:
        st.dataframe(drivers_df, width="stretch", hide_index=True)

    st.divider()
    query = st.text_input(
        "Ask Support Intelligence (RAG)",
        value="What are customers complaining about regarding buffering and price increases, and what retention playbooks apply?",
    )
    if st.button("Search Tickets & Playbooks", type="primary") or query:
        rag_idx = get_rag_index()
        res = query_support_intelligence(query, index=rag_idx, api_key=api_key)
        st.markdown(res["answer"])

        k_col, t_col = st.columns(2)
        with k_col:
            st.markdown("**Retrieved Knowledge Base Playbooks**")
            for k in res["knowledge_base_hits"]:
                with st.expander(f"{k['title']} (score: {k['score']})"):
                    st.markdown(k["content"])
        with t_col:
            st.markdown("**Retrieved Support Tickets**")
            for t in res["ticket_hits"]:
                st.info(f"**{t['title']}** (score: {t['score']})\n\n{t['content']}")


def render_ai_copilot(df: pd.DataFrame, api_key: str | None) -> None:
    st.title("AI Analytics Copilot")
    st.caption(
        "Unified conversational copilot supporting Text-to-SQL, RAG Support Intelligence, "
        "Root-Cause Analysis, Prediction Explanations, Retention Recommendations, and Automated Business Reports."
    )

    col_m, col_hint = st.columns([1, 2])
    with col_m:
        mode = st.selectbox("Copilot Mode", MODES, index=0)
    with col_hint:
        st.markdown("**Quick Prompts:**")
        q_cols = st.columns(3)
        sample_prompts = [
            "Show active MRR, churn rate, and avg LTV by country",
            "Why are High and Critical risk subscribers churning?",
            "Explain prediction for NFX-100001",
            "What buffering complaints appear in support tickets?",
            "Recommend retention actions to maximize saved LTV",
            "Generate an executive business report",
        ]
        clicked_prompt = None
        for idx, p in enumerate(sample_prompts):
            if q_cols[idx % 3].button(p, key=f"quick_{idx}"):
                clicked_prompt = p

    if "copilot_history" not in st.session_state:
        st.session_state["copilot_history"] = []

    for msg in st.session_state["copilot_history"]:
        with st.chat_message(msg["role"]):
            if msg.get("capability"):
                st.markdown(f"<span class='badge-red'>{msg['capability']}</span>", unsafe_allow_html=True)
            st.markdown(msg["content"])
            if msg.get("sql"):
                with st.expander("Executed DuckDB SQL"):
                    st.code(msg["sql"], language="sql")
            if msg.get("dataframe") is not None and not msg["dataframe"].empty:
                st.dataframe(msg["dataframe"], width="stretch", hide_index=True)

    user_input = st.chat_input("Ask about churn drivers, SQL metrics, support tickets, customer IDs (NFX-...), or retention ROI...")
    prompt_to_run = clicked_prompt or user_input

    if prompt_to_run:
        st.session_state["copilot_history"].append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing warehouse, ML predictions, and support corpus..."):
                out = run_copilot_query(
                    query=prompt_to_run,
                    mode=mode,
                    rag_index=get_rag_index(),
                    api_key=api_key,
                )
            st.markdown(f"<span class='badge-red'>{out['capability']}</span>", unsafe_allow_html=True)
            st.markdown(out["answer"])
            if out.get("sql"):
                with st.expander("Executed DuckDB SQL"):
                    st.code(out["sql"], language="sql")
            res_df = out.get("dataframe")
            if res_df is not None and not res_df.empty:
                st.dataframe(res_df, width="stretch", hide_index=True)

            st.session_state["copilot_history"].append(
                {
                    "role": "assistant",
                    "capability": out["capability"],
                    "content": out["answer"],
                    "sql": out.get("sql"),
                    "dataframe": res_df,
                }
            )


def main() -> None:
    ensure_artifacts_ready()
    df = load_intelligence_df()
    metrics = load_metrics()

    with st.sidebar:
        st.markdown("## 🎬 Netflix Intelligence")
        page = st.radio(
            "Navigation",
            [
                "Executive Overview & Reports",
                "AI Analytics Copilot",
                "Churn & Explainability",
                "Segmentation & CLV",
                "Support Intelligence (RAG)",
                "SQL Analytics & Warehouse",
            ],
        )
        st.divider()
        api_key_input = st.text_input(
            "Optional OpenAI API Key",
            type="password",
            help="Optional: enables LLM phrasing & SQL synthesis. Without a key, all capabilities run via the local intelligence engine.",
        )
        active_key = api_key_input.strip() or None
        mode_label = "LLM + Local Hybrid" if is_llm_available(active_key) else "Local Intelligence Engine"
        st.caption(f"Copilot Engine: **{mode_label}**")

        if st.button("Rebuild Data & Retrain Models"):
            with st.spinner("Regenerating data, rebuilding DuckDB warehouse, and retraining models..."):
                generate_netflix_dataset(n_customers=5000, seed=42)
                build_warehouse()
                run_ml_pipeline()
                st.cache_data.clear()
                st.cache_resource.clear()
            st.rerun()

    if page == "Executive Overview & Reports":
        render_executive_overview(df, metrics, active_key)
    elif page == "AI Analytics Copilot":
        render_ai_copilot(df, active_key)
    elif page == "Churn & Explainability":
        render_churn_and_explainability(df, metrics, active_key)
    elif page == "Segmentation & CLV":
        render_segmentation_and_clv(df, metrics)
    elif page == "Support Intelligence (RAG)":
        render_support_rag(active_key)
    elif page == "SQL Analytics & Warehouse":
        render_sql_warehouse()


if __name__ == "__main__":
    main()
