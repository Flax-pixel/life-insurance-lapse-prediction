# Life Insurance Lapse Prediction — Cox Model vs XGBoost

An actuarial data science project predicting life insurance policy lapse using survival analysis (Kaplan-Meier + Cox Proportional Hazards) benchmarked against a tuned XGBoost classifier — combining actuarial modelling techniques with modern machine learning.

---

## Motivation

Built to apply actuarial and data science skills to a real life insurance problem — lapse prediction is one of the most commercially important challenges in life insurance, directly affecting pricing, reserving, and customer retention strategy.

---

## What is Lapse Prediction?

A policy lapses when a policyholder stops paying premiums and the policy terminates. Predicting which policies are likely to lapse allows insurers to:
- Intervene early with retention offers
- Price policies more accurately
- Improve cashflow forecasting and reserving

---

## Dataset

Since individual-level life insurance lapse data is proprietary and not publicly available, a synthetic dataset of 50,000 policies was generated using actuarially grounded relationships based on SOA lapse study findings:

- Overall lapse rate: 8.3% — consistent with industry benchmarks
- Year 1 lapse rate: 23% — captures the shock lapse effect
- Year 6+ lapse rate: ~6-7% — stabilises for long-tenure policies
- Smokers lapse at 11.8% vs 7.5% for non-smokers

**Features:**

| Feature | Description |
|---|---|
| Age | Age of policyholder at issue (18-65) |
| Gender | M / F |
| MaritalStatus | Married / Single / Divorced |
| Smoker | Yes / No |
| PolicyType | Term / WholeLife |
| PolicyDuration | Years policy has been active (1-20) |
| SumAssured | Death benefit amount (£100k-£2M) |
| AnnualPremium | Annual premium derived from age, sum assured, smoker status |
| PSA_Ratio | Annual premium / Sum assured (affordability measure) |
| Age_at_Expiry | Age + PolicyDuration |
| LogPremium | Log transformed annual premium |

---

## Project Structure

```
Life-Insurance-Lapse/
│
├── simulate_lapse.py     # Generates synthetic dataset with actuarial relationships
├── lapse.py              # Data cleaning and feature engineering
├── ml_model.py           # XGBoost classifier, tuning, SHAP explainability
├── EDA.R                 # Kaplan-Meier survival curves and exploratory analysis
├── Cox_Model.R           # Cox Proportional Hazards model
├── lapse_data.csv        # Raw simulated dataset
├── lapse_data_clean.csv  # Cleaned and encoded dataset
└── README.md
```

---

## Methodology

### 1. Data Simulation (Python)
Generated 50,000 synthetic policies encoding actuarially grounded lapse behaviour — shock lapse effect in early years, premium affordability pressure, smoker loading, and marital status effects.

### 2. Feature Engineering (Python)
- `PSA_Ratio` — premium to sum assured ratio, captures affordability
- `Age_at_Expiry` — age at policy end, captures lifecycle stage
- `LogPremium` — log transformed premium to handle right skew

### 3. EDA — Kaplan-Meier Survival Curves (R)
Visualised lapse survival curves by key risk factors:
- **Smoker status** — clearest separation, smokers lapse significantly more after year 5
- **Marital status** — single policyholders lapse most, gap widens after year 15
- **Policy type** — modest difference, Term lapses slightly more at tail end
- **Gender** — minimal effect

### 4. Cox Proportional Hazards Model (R)
Fitted a survival model to quantify which features drive lapse hazard:
- PolicyDuration is the time variable, Lapsed is the event indicator
- All main features included — no significant interactions found
- Concordance: 0.591

### 5. XGBoost Classifier (Python)
- Tuned with RandomizedSearchCV (20 iterations, 3-fold CV)
- `scale_pos_weight=11` to handle class imbalance (91.7% non-lapsed)
- SHAP values for explainability
- AUC: 0.648

---

## Results

| Model | Metric | Score |
|---|---|---|
| Cox Proportional Hazards | Concordance | 0.591 |
| XGBoost (tuned) | AUC | 0.648 |

XGBoost meaningfully outperformed the Cox model — a 5.7 percentage point improvement in discrimination. Unlike the motor insurance project where both models performed nearly identically, here ML provides a genuine advantage.

---

## Key Findings

**PolicyDuration is the dominant predictor** — short duration policies have dramatically higher lapse risk, capturing the shock lapse effect. This was the strongest feature in both models.

**Smoker status is the strongest categorical predictor** — smokers have 36% higher lapse hazard than non-smokers in the Cox model, consistent across both approaches.

**Engineered features behaved differently across models** — `Age_at_Expiry` and `LogPremium` caused convergence issues in the Cox model due to multicollinearity with existing features, but both appeared as meaningful predictors in the XGBoost SHAP plot. This highlights a key difference between the two approaches — XGBoost is non-parametric and handles correlated features much more robustly than Cox which assumes proportional hazards.

**No significant interactions found** — Smoker×PolicyType and MaritalStatus×PolicyType interactions were both insignificant in the Cox model, suggesting the main effects are sufficient for this dataset.

---

## Limitations & Future Work

- Dataset is simulated — real insurance data with richer features (payment history, economic conditions, agent behaviour, claim history) would be expected to significantly improve both models
- Both models could be improved with more features and tuning over time
- A time-varying Cox model would better capture how risk factors change over the policy lifetime
- Adding economic variables (interest rates, unemployment) as external covariates is a known improvement in lapse modelling literature

---

## Tools & Libraries

**Python:** pandas, numpy, scikit-learn, xgboost, shap, matplotlib

**R:** survival, survminer, ggplot2, dplyr

---

## Setup

**1. Clone the repo:**
```bash
git clone https://github.com/Flax-pixel/life-insurance-lapse.git
cd life-insurance-lapse
```

**2. Install Python dependencies:**
```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib
```

**3. Install R packages:**
```r
install.packages(c("survival", "survminer", "ggplot2", "dplyr"))
```

**4. Generate the dataset:**
```bash
python simulate_lapse.py
```

**5. Clean and engineer features:**
```bash
python lapse.py
```

**6. Run EDA and Cox model in RStudio:**
- Open and run `EDA.R`
- Open and run `Cox_Model.R`

**7. Run XGBoost:**
```bash
python ml_model.py
```

---

## Built With

Python · R · XGBoost · survival · survminer · SHAP · pandas · scikit-learn
