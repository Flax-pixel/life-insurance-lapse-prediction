import pandas as pd
import numpy as np

df = pd.read_csv('lapse_data.csv')

df['PSA_Ratio'] = df['AnnualPremium'] / df['SumAssured']
df['Age_at_Expiry'] = df['Age'] + df['PolicyDuration']
df['LogPremium'] = np.log(df['AnnualPremium'])

cat_cols = df.select_dtypes(include='str').columns
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)
df = df.drop(columns=['PolicyID'])

df.to_csv('lapse_data_clean.csv', index=False)