import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
import shap

df = pd.read_csv('lapse_with_cox_preds.csv')
cat_cols = df.select_dtypes(include='str').columns
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
df = df.drop(columns= ['PolicyID', 'cox_pred'])

#------------splitting data----------
X = df.drop(columns= 'Lapsed')
y = df['Lapsed']

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

#-------------training model---------
param_dist = {
    'n_estimators': [100, 200, 300, 500],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5, 6],
    'subsample': [0.6, 0.7, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 1.0]
}

random_search = RandomizedSearchCV(
    estimator=XGBClassifier(scale_pos_weight=11, random_state=42),
    param_distributions=param_dist,
    n_iter=20,
    cv=3,
    scoring='roc_auc',
    random_state=42,
    verbose=1
)

random_search.fit(X_train, y_train)
print("Best params:", random_search.best_params_)

best_model = random_search.best_estimator_
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"AUC: {roc_auc_score(y_test, y_prob):.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Compute SHAP values
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

# Summary plot
shap.summary_plot(shap_values, X_test)