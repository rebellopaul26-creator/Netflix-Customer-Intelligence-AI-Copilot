# Netflix Customer Intelligence & AI Analytics Copilot

An end-to-end **Data Science, Analytics Engineering, Machine Learning, and Generative AI** project modeled on Netflix's subscription business, integrated into an interactive **Streamlit** application.

## Key Capabilities

1. **Data Engineering & DuckDB SQL Warehouse**
   - Generates a realistic multi-table Netflix subscription dataset (`customers`, `subscriptions`, `watch_activity`, `billing_events`, `support_tickets`).
   - Builds DuckDB analytical views (`mart_customer_360`, `mart_plan_economics`, `mart_cohort_retention`, `mart_country_performance`, `mart_support_drivers`, `mart_customer_intelligence`).
   - Includes a read-only SQL Analytics Explorer with curated business queries.

2. **Machine Learning Suite**
   - **Churn Prediction**: Benchmarks Logistic Regression, Random Forest, and HistGradientBoosting on stratified holdout splits (ROC-AUC, PR-AUC, F1, Brier score, permutation importance).
   - **Customer Segmentation**: Behavioral & RFM K-Means clustering with 2D PCA projection and named personas (*Binge Loyalists*, *Family Multi-Profile Households*, *Dormant & At-Risk Viewers*, etc.).
   - **Customer Lifetime Value (CLV / LTV)**: Survival-discounted gross margin estimation (`12m CLV`, `24m CLV`, `Expected LTV`) plus Ridge LTV driver modeling.

3. **AI Analytics Copilot**
   - **Text-to-SQL**: Translates natural-language analytics questions into validated read-only DuckDB SQL.
   - **RAG Support Intelligence**: TF-IDF semantic retrieval over support tickets and retention playbooks (`knowledge_base/*.md`).
   - **Prediction Explanations & What-If Simulator**: Local model-faithful feature contributions and counterfactual scenarios per subscriber.
   - **Root-Cause Analysis (RCA)**: Isolates statistically significant drivers for high-risk cohorts, regions, or plan tiers.
   - **Retention Recommendations**: ROI-ranked Next-Best-Action engine calculating projected saved LTV.
   - **Automated Business Reports**: One-click Executive Briefs exportable as Markdown.

> **Zero-API Fallback + Optional LLM Mode:** Works 100% locally out of the box via deterministic intelligence engines, and optionally enhances synthesis & Text-to-SQL when `OPENAI_API_KEY` is provided in `.env` or the Streamlit sidebar.

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run end-to-end data + warehouse + ML pipeline
python run_pipeline.py

# 3. Run automated test suite
pytest -v

# 4. Launch Streamlit application
streamlit run app.py
```
