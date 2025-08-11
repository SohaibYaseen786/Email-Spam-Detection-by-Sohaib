# --- 1. Import Necessary Libraries ---
print("--- Importing Libraries ---")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib # Used for saving and loading the model
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

# --- 2. Load and Explore the Dataset ---
print("--- Loading Dataset ---")
# The dataset URL for the Spambase dataset from the UCI Machine Learning Repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data"

# Define column names based on the dataset documentation
col_names = [f'feature_{i}' for i in range(57)] + ['spam']

# Load the data
try:
    df = pd.read_csv(url, header=None, names=col_names)
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()


# --- 3. Exploratory Data Analysis (EDA) ---
print("\n--- Performing Exploratory Data Analysis ---")

# Display basic information and statistics
print("\n--- Dataset Info ---")
df.info()
print("\n--- Summary Statistics ---")
print(df.describe())

# Visualize the class distribution
plt.figure(figsize=(8, 6))
sns.countplot(x='spam', data=df)
plt.title('Distribution of Spam (1) vs. Not Spam (0)')
plt.xlabel('Email Type')
plt.ylabel('Count')
plt.xticks([0, 1], ['Not Spam', 'Spam'])
plt.savefig('spam_distribution.png')
plt.close()
print("Saved spam distribution plot to 'spam_distribution.png'")


# --- 4. Data Preprocessing ---
print("\n--- Preprocessing Data ---")

# Separate features (X) and target (y)
X = df.drop('spam', axis=1)
y = df['spam']

# Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# Scale the features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features have been scaled.")


# --- 5. Model Training and Hyperparameter Tuning ---
print("\n--- Training and Tuning Random Forest Model ---")
# Based on previous analysis, Random Forest performed best.
# We will focus on tuning and saving this model.
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

# Use GridSearchCV to find the best hyperparameters
grid_rf = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid_rf,
    cv=5, # 5-fold cross-validation
    scoring='roc_auc',
    n_jobs=-1 # Use all available CPU cores
)

grid_rf.fit(X_train_scaled, y_train)

# Get the best model from the grid search
best_rf_model = grid_rf.best_estimator_
print(f"Best Random Forest Params: {grid_rf.best_params_}")


# --- 6. Model Evaluation ---
print("\n--- Evaluating Best Model ---")

y_pred = best_rf_model.predict(X_test_scaled)
y_prob = best_rf_model.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"ROC-AUC Score: {roc_auc:.4f}")

# --- 7. Create and Save Visualizations ---

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Spam', 'Spam'], yticklabels=['Not Spam', 'Spam'])
plt.title('Confusion Matrix - Tuned Random Forest')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('confusion_matrix_final_model.png')
plt.close()
print("Saved confusion matrix plot.")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, label=f'Random Forest (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Chance (AUC = 0.500)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for Final Model')
plt.legend(loc='lower right')
plt.grid(True)
plt.savefig("roc_curve_final_model.png")
plt.close()
print("Saved ROC curve plot.")


# --- 8. Save the Final Model and Scaler ---
print("\n--- Saving Model and Scaler ---")

# Save the trained Random Forest model
joblib.dump(best_rf_model, 'spam_detector_model.joblib')
print("Model saved as 'spam_detector_model.joblib'")

# IMPORTANT: Save the scaler object as well.
# You need it to transform new data before making predictions.
joblib.dump(scaler, 'scaler.joblib')
print("Scaler saved as 'scaler.joblib'")


# --- 9. Example of How to Load and Use the Model ---
print("\n--- Usage Example ---")
# This part is for demonstrating how you would use the saved files in a different script.

# Load the model and scaler
loaded_model = joblib.load('spam_detector_model.joblib')
loaded_scaler = joblib.load('scaler.joblib')
print("Model and scaler loaded successfully.")

# Get a single sample from the test set to simulate new, unseen data
sample_email_features = X_test.iloc[[0]]

# Scale the new data using the LOADED scaler
sample_email_scaled = loaded_scaler.transform(sample_email_features)

# Make a prediction
prediction = loaded_model.predict(sample_email_scaled)
prediction_proba = loaded_model.predict_proba(sample_email_scaled)

print(f"\nSample Email Features:\n{sample_email_features.T.to_string()}")
print(f"\nPrediction (0=Not Spam, 1=Spam): {prediction[0]}")
print(f"Prediction Probability [Not Spam, Spam]: {prediction_proba[0]}")

print("\n--- Analysis and Saving Complete ---")