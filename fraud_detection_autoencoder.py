import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Load dataset
df = pd.read_csv('creditcard.csv')
X = df.drop('Class', axis=1).values
y = df['Class'].values

# Train-test split
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = X_train_full[y_train_full == 0]  # only normal for training

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Autoencoder using MLPRegressor
autoencoder = MLPRegressor(hidden_layer_sizes=(20, 10, 20),
                           activation='relu',
                           max_iter=50,
                           random_state=42)
autoencoder.fit(X_train_scaled, X_train_scaled)

# Reconstruction error
recon = autoencoder.predict(X_test_scaled)
errors = np.mean((X_test_scaled - recon) ** 2, axis=1)

# Threshold
threshold = np.percentile(errors, 95)
y_pred = (errors > threshold).astype(int)

# Results
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("AUC (ROC):", roc_auc_score(y_test, errors))

import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.close()

