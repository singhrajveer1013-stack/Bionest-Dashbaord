
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import roc_curve, auc
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(layout="wide")

# Load data
df = pd.read_csv("data.csv")

st.sidebar.title("🌱 EcoVerge AI Platform")
st.sidebar.markdown("Smart Packaging Intelligence")

menu = st.sidebar.radio("Navigate", [
    "EDA & Overview",
    "Segmentation",
    "Classification",
    "Association",
    "Regression",
    "Strategy",
    "New Customer AI"
])

st.title("🌱 EcoVerge Decision Intelligence System")

# Encode
df_enc = df.copy()
encoders = {}
for col in df_enc.columns:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col].astype(str))
    encoders[col] = le

# ---------- EDA ----------
if menu == "EDA & Overview":
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Customers", len(df))
    c2.metric("Top Segment", df["business_type"].mode()[0])
    c3.metric("Switch %", round((df["switch_likelihood"]=="Very Likely").mean()*100,2))
    c4.metric("Top Barrier", df["switch_barrier"].mode()[0])

    t1,t2,t3 = st.tabs(["Demographics","Operations","Behavior"])

    with t1:
        st.plotly_chart(px.histogram(df, x="business_type"))
        st.plotly_chart(px.histogram(df, x="city_tier"))

    with t2:
        st.plotly_chart(px.histogram(df, x="monthly_volume"))
        st.plotly_chart(px.histogram(df, x="monthly_spend"))

    with t3:
        st.plotly_chart(px.histogram(df, x="sustainability_importance"))
        st.plotly_chart(px.histogram(df, x="customer_demand"))

# ---------- SEGMENTATION ----------
elif menu == "Segmentation":
    X = df_enc.drop("switch_likelihood", axis=1)
    kmeans = KMeans(n_clusters=4, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X)

    st.plotly_chart(px.histogram(df, x="Cluster", color="Cluster"))

# ---------- CLASSIFICATION ----------
elif menu == "Classification":
    X = df_enc.drop("switch_likelihood", axis=1)
    y = df_enc["switch_likelihood"]

    model = RandomForestClassifier()
    model.fit(X, y)

    probs = model.predict_proba(X)
    st.write("Model trained")

    # Feature importance
    imp = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    st.subheader("Feature Importance")
    st.bar_chart(imp.set_index("Feature"))

# ---------- ASSOCIATION ----------
elif menu == "Association":
    df_bool = df_enc.applymap(lambda x: 1 if x > 0 else 0)
    freq = apriori(df_bool, min_support=0.1, use_colnames=True)
    rules = association_rules(freq, metric="confidence", min_threshold=0.5)

    st.dataframe(rules[['antecedents','consequents','confidence','lift']])

# ---------- REGRESSION ----------
elif menu == "Regression":
    y = df_enc["monthly_spend"]
    X = df_enc.drop("monthly_spend", axis=1)

    model = RandomForestRegressor()
    model.fit(X, y)

    st.success("Spend prediction model ready")

# ---------- STRATEGY ----------
elif menu == "Strategy":
    st.markdown("### 🎯 AI Strategy Engine")
    st.write("High probability + high spend → Contract deals")
    st.write("High probability + low spend → Discount funnel")
    st.write("Low probability → Awareness campaigns")

# ---------- NEW CUSTOMER ----------
elif menu == "New Customer AI":
    X = df_enc.drop("switch_likelihood", axis=1)
    y = df_enc["switch_likelihood"]

    model = RandomForestClassifier()
    model.fit(X, y)

    inputs = {}
    for col in X.columns:
        inputs[col] = st.selectbox(col, encoders[col].classes_)

    if st.button("Predict"):
        input_df = pd.DataFrame([inputs])
        for col in input_df.columns:
            input_df[col] = encoders[col].transform(input_df[col])

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df).max()

        st.success(f"Prediction: {pred}")
        st.info(f"Confidence: {round(prob*100,2)}%")
