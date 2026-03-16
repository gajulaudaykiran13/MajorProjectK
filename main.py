import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# Load Dataset (CSV must be in same folder)
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")


# Display dataset info
print(df.head())
print(df.info())
print(df.describe())


# Drop customerID column
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)


# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Remove missing values
df.dropna(inplace=True)


# Encode categorical columns
le = LabelEncoder()

for column in df.columns:
    if df[column].dtype == "object":
        df[column] = le.fit_transform(df[column])


# Split features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]


# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Standardization
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)


# Decision Tree
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)


# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)


# Accuracy
print("Logistic Regression Accuracy:", accuracy_score(y_test, pred_lr))
print("Decision Tree Accuracy:", accuracy_score(y_test, pred_dt))
print("Random Forest Accuracy:", accuracy_score(y_test, pred_rf))


# Confusion Matrix
cm = confusion_matrix(y_test, pred_rf)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# Classification Report
print(classification_report(y_test, pred_rf))


# Feature Importance
importance = rf.feature_importances_
feature_names = X.columns

plt.figure(figsize=(10,6))
sns.barplot(x=importance, y=feature_names)
plt.title("Feature Importance")
plt.show()


# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)


# Save model
with open("churn_model.pkl", "wb") as f:
    pickle.dump(rf, f)


print("Scaler and Model saved successfully!")


# Prediction Function
def predict_churn(data):

    data = scaler.transform([data])
    prediction = rf.predict(data)

    if prediction[0] == 1:
        return "Customer Will Churn"
    else:
        return "Customer Will Stay"


# Example prediction
sample = X.iloc[0].values
print(predict_churn(sample))