import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.title("📊 Telco Customer Churn Prediction")

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Drop customerID
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)

# Encode categorical features and save encoders
le_dict = {}
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le

# Features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numeric features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train Random Forest with class balance
model = RandomForestClassifier(class_weight="balanced", random_state=42)
model.fit(X_train_scaled, y_train)

st.header("Enter Customer Details")

# Prepare input array
input_data = []

for col in X.columns:
    if col in le_dict:  # categorical
        options = le_dict[col].classes_.tolist()  # original category labels
        value = st.selectbox(f"{col}", options)
        encoded_value = le_dict[col].transform([value])[0]
        input_data.append(encoded_value)
    else:  # numeric
        min_val = int(df[col].min())
        max_val = int(df[col].max())
        value = st.number_input(f"{col}", min_value=min_val, max_value=max_val, value=min_val)
        input_data.append(float(value))

# Predict button
if st.button("Predict Churn"):
    arr = np.array(input_data).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    pred = model.predict(arr_scaled)
    pred_prob = model.predict_proba(arr_scaled)[0][1]

    if pred[0] == 1:
        st.error(f"⚠ Customer Will Churn ({pred_prob*100:.2f}% probability)")
    else:
        st.success(f"✅ Customer Will Stay ({(1-pred_prob)*100:.2f}% probability)")