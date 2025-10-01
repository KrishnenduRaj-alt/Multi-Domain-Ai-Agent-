import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

# Load data
df = pd.read_csv("data/simulated_medical_store_data_updated.csv", parse_dates=['date'])

# Standardize column names: lowercase and strip spaces
df.columns = df.columns.str.strip().str.lower()

# Check that the column exists
if 'total_sale' not in df.columns:
    raise KeyError("The CSV file does not contain a 'total_sale' column.")

# Inject anomalies (10% of rows)
df = df.copy()
n_anoms = int(0.1 * len(df))
anom_indices = np.random.choice(df.index, size=n_anoms, replace=False)
df['label'] = 0
df.loc[anom_indices, 'total_sale'] *= 3  # make sales unusually high
df.loc[anom_indices, 'label'] = 1       # mark as anomaly

# Features and labels
X = df[['total_sale']]
y_true = df['label']

# Fit Isolation Forest
model = IsolationForest(contamination=0.1, random_state=42)
y_pred = model.fit_predict(X)
y_pred = np.where(y_pred == -1, 1, 0)  # convert -1 (anomaly) to 1

# Print metrics
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\nAnomaly Detection Metrics:")
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)

# Optional: print a few predictions
print("\nSample predictions:")
print(df[['total_sale', 'label']].head(20))
print("Predicted anomalies:", y_pred[:20])
