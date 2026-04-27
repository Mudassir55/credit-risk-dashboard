# ================================
# CREDIT RISK MODEL TRAINING FILE
# ================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# -------------------------------
# STEP 1: LOAD DATA
# -------------------------------
print("Loading dataset...")
df = pd.read_csv("data/application_train.csv")

# -------------------------------
# STEP 2: SELECT IMPORTANT COLUMNS
# (Dashboard compatible features)
# -------------------------------
df = df[['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'TARGET']]

print("Selected Columns:")
print(df.head())

# -------------------------------
# STEP 3: HANDLE MISSING VALUES
# -------------------------------
df.fillna(df.median(), inplace=True)

# -------------------------------
# STEP 4: SPLIT FEATURES & TARGET
# -------------------------------
X = df.drop("TARGET", axis=1)
y = df["TARGET"]

# -------------------------------
# STEP 5: TRAIN-TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# -------------------------------
# STEP 6: TRAIN MODEL
# -------------------------------
print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------------------
# STEP 7: PREDICTIONS
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# STEP 8: EVALUATION
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

# -------------------------------
# STEP 9: CONFUSION MATRIX
# -------------------------------
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(cm)
disp.plot()
plt.title("Confusion Matrix")

# Save confusion matrix
plt.savefig("confusion_matrix.png")

# Show confusion matrix
plt.show()

# -------------------------------
# STEP 10: ACCURACY GRAPH
# -------------------------------
models = ["Logistic Regression"]
accuracies = [accuracy]

plt.figure()
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")

# Save accuracy graph
plt.savefig("accuracy_graph.png")

# Show graph
plt.show()

# -------------------------------
# STEP 11: SAVE MODEL
# -------------------------------
joblib.dump(model, "model.pkl")
joblib.dump(accuracy, "accuracy.pkl")

# -------------------------------
# STEP 12: SAVE FILES FOR DASHBOARD
# -------------------------------
X_test.to_csv("X_test.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("Test data saved (X_test.csv, y_test.csv) ✅")

print("Model saved as model.pkl")
print("Training complete ✅")
