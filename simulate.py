import pandas as pd
import numpy as np

np.random.seed(42)
N = 50000

# ── Feature Generation ────────────────────────────────────────────────────────

age = np.random.randint(18, 66, N)
gender = np.random.choice(['M', 'F'], N, p=[0.55, 0.45])
marital_status = np.random.choice(['Married', 'Single', 'Divorced'], N, p=[0.55, 0.30, 0.15])
smoker = np.random.choice(['Yes', 'No'], N, p=[0.20, 0.80])
policy_type = np.random.choice(['Term', 'WholeLife'], N, p=[0.65, 0.35])
policy_duration = np.random.randint(1, 21, N)  # years policy has been active

# Sum assured — older and male policyholders tend to have higher cover
sum_assured = np.where(
    gender == 'M',
    np.random.choice([100000, 250000, 500000, 750000, 1000000, 1500000, 2000000], N,
                     p=[0.10, 0.30, 0.30, 0.15, 0.10, 0.03, 0.02]),
    np.random.choice([100000, 250000, 500000, 750000, 1000000, 1500000, 2000000], N,
                     p=[0.15, 0.35, 0.28, 0.12, 0.07, 0.02, 0.01])
)

# Annual premium — derived from age, sum assured, smoker status
base_rate = 0.003 + (age - 18) * 0.0002
smoker_loading = np.where(smoker == 'Yes', 1.5, 1.0)
type_loading = np.where(policy_type == 'WholeLife', 1.8, 1.0)
annual_premium = (sum_assured * base_rate * smoker_loading * type_loading).round(2)

# Add some noise to premium
annual_premium = (annual_premium * np.random.uniform(0.9, 1.1, N)).round(2)

# ── Lapse Probability ─────────────────────────────────────────────────────────
# Based on SOA lapse study findings — actuarially grounded relationships

# Log-odds baseline
log_odds = -2.5  # base lapse rate ~8% per year

# Early policy years — shock lapse effect (years 1-2 have higher lapse rates)
log_odds += np.where(policy_duration == 1, 1.2,
            np.where(policy_duration == 2, 0.7,
            np.where(policy_duration <= 5, 0.2, -0.3)))

# Higher premium increases lapse probability
premium_scaled = (annual_premium - annual_premium.mean()) / annual_premium.std()
log_odds += 0.4 * premium_scaled

# Older policyholders lapse less
age_scaled = (age - age.mean()) / age.std()
log_odds += -0.3 * age_scaled

# Smokers lapse more
log_odds += np.where(smoker == 'Yes', 0.3, 0.0)

# Single policyholders lapse more than married
log_odds += np.where(marital_status == 'Single', 0.25,
            np.where(marital_status == 'Divorced', 0.15, 0.0))

# Whole life lapses less than term (higher commitment)
log_odds += np.where(policy_type == 'WholeLife', -0.4, 0.0)

# Higher sum assured — more committed policyholders
sa_scaled = (sum_assured - sum_assured.mean()) / sum_assured.std()
log_odds += -0.2 * sa_scaled

# Gender effect — small, males lapse slightly more
log_odds += np.where(gender == 'M', 0.1, 0.0)

# Convert log-odds to probability
lapse_prob = 1 / (1 + np.exp(-log_odds))

# Draw binary lapse outcome
lapsed = np.random.binomial(1, lapse_prob)

# ── Assemble Dataset ──────────────────────────────────────────────────────────

df = pd.DataFrame({
    'PolicyID': range(1, N + 1),
    'Age': age,
    'Gender': gender,
    'MaritalStatus': marital_status,
    'Smoker': smoker,
    'PolicyType': policy_type,
    'PolicyDuration': policy_duration,
    'SumAssured': sum_assured,
    'AnnualPremium': annual_premium,
    'Lapsed': lapsed
})

# ── Summary ───────────────────────────────────────────────────────────────────

print(f"Dataset shape: {df.shape}")
print(f"Lapse rate: {df['Lapsed'].mean():.1%}")
print(f"Lapse rate by policy year:")
print(df.groupby('PolicyDuration')['Lapsed'].mean().round(3).head(10))
print(f"\nLapse rate by smoker status:")
print(df.groupby('Smoker')['Lapsed'].mean().round(3))
print(f"\nLapse rate by policy type:")
print(df.groupby('PolicyType')['Lapsed'].mean().round(3))

df.to_csv('lapse_data.csv', index=False)
print("\nSaved to lapse_data.csv")