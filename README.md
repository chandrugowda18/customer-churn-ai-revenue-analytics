# Customer Churn Prediction & AI-Enabled Revenue Analytics

An end-to-end machine learning and Applied AI analytics pipeline that identifies high-risk subscription customers, quantifies annualized revenue-at-risk, explains attrition drivers via SHAP, and translates statistical outputs into an executive retention briefing using Google Gemini.

## Business Problem
Subscription businesses lose significant recurring revenue to preventable customer churn. Traditional dashboards report historical churn rates but fail to isolate individual revenue exposure or translate complex ML feature weights into actionable retention strategies for non-technical executives.

## Solution Architecture
1. **Data Engineering & Statistical Validation (`Pandas`, `SciPy`):** Processed 7,043 customer billing and service records, engineered annualized revenue and spend-velocity features, and validated spend differences via two-sample t-tests ($p < 0.0001$).
2. **Predictive Modeling (`XGBoost`, `Scikit-Learn`):** Trained a class-weighted XGBoost classifier achieving **~0.84 ROC-AUC**, segmenting accounts into Low, Medium, and High Churn Risk tiers.
3. **Model Explainability (`SHAP`):** Quantified global and customer-level churn drivers—identifying month-to-month contracts, early tenure (<6 months), and unbundled Fiber Optic plans as primary attrition catalysts.
4. **Applied AI Executive Briefing (`Google GenAI SDK`):** Automated C-suite narrative generation using Gemini (`gemini-2.5-flash`) to convert model metrics and revenue exposure into prioritized retention actions.

## Key Business Impact
* **Revenue Exposure Quantified:** Isolated **$1.1M+ in annualized revenue** sitting in the High-Risk tier (>65% churn probability).
* **Actionable Retention Targeting:** Exported the top 250 high-value at-risk accounts (`outputs/high_risk_churn_targets.csv`), projecting **$275K+ in recoverable annual revenue** at a conservative 25% campaign conversion rate.
* **Reporting Efficiency:** Reduced manual post-analysis executive summary drafting from hours to seconds via automated LLM synthesis.

## Repository Structure
* `notebooks/Customer_Churn_AI_Revenue_Analytics.ipynb` — Complete Google Colab workflow
* `outputs/shap_feature_importance.png` — Top 10 SHAP churn drivers visualization
* `outputs/high_risk_churn_targets.csv` — Prioritized customer retention list
* `outputs/executive_revenue_briefing.md` — AI-generated executive summary
