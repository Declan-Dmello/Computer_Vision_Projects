import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# 1. Simulate Synthetic Data
np.random.seed(42)
n_samples = 500

# Create synthetic data (same as the previous code)
normal_data = {
    'avg_daily_hours': np.random.normal(8, 1, n_samples),
    'late_night_activity': np.random.binomial(1, 0.2, n_samples),
    'sentiment_score': np.random.normal(0.2, 0.3, n_samples),
    'response_delay_minutes': np.random.normal(10, 5, n_samples),
    'self_reported_stress': np.random.normal(4, 2, n_samples)
}

n_anomalies = int(0.1 * n_samples)
anomaly_data = {
    'avg_daily_hours': np.random.choice([3, 12, 14], n_anomalies),
    'late_night_activity': np.ones(n_anomalies),
    'sentiment_score': np.random.normal(-0.6, 0.2, n_anomalies),
    'response_delay_minutes': np.random.normal(40, 10, n_anomalies),
    'self_reported_stress': np.random.normal(8, 1, n_anomalies)
}

df_normal = pd.DataFrame(normal_data)
df_anomaly = pd.DataFrame(anomaly_data)

df = pd.concat([df_normal, df_anomaly], ignore_index=True)
df = df.sample(frac=1).reset_index(drop=True)

# 2. Detection Model (IsolationForest)
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(df)

df['anomaly'] = model.predict(df)
df['anomaly'] = df['anomaly'].map({1: 0, -1: 1})

# 3. Deep Learning Model (with anomaly as a feature)
df['anomaly_as_feature'] = df['anomaly']
df_dl = df[['avg_daily_hours', 'late_night_activity', 'sentiment_score',
            'response_delay_minutes', 'self_reported_stress', 'anomaly_as_feature']]

fnn = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=[6]),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

fnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
labels = df['anomaly']
fnn.fit(df_dl, labels, epochs=10, batch_size=32)

df['predicted_risk'] = fnn.predict(df_dl)
df['predicted_risk'] = (df['predicted_risk'] > 0.5).astype(int)

# Sidebar for navigation
st.sidebar.title("Remote Worker Addiction Detection")
sidebar_option = st.sidebar.radio("Select a Section",
                                  ["Overview", "Confusion Matrix", "ROC Curve", "Support Recommendations"])

if sidebar_option == "Overview":
    st.title("Remote Worker Addiction Detection")
    st.write("## Data Sample")
    st.dataframe(df.head())

elif sidebar_option == "Confusion Matrix":
    st.title("Confusion Matrix")
    cm = confusion_matrix(df['anomaly'], df['predicted_risk'])
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "At Risk"],
                yticklabels=["Normal", "At Risk"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    st.pyplot(fig)

elif sidebar_option == "ROC Curve":
    st.title("ROC Curve")
    fpr, tpr, _ = roc_curve(df['anomaly'], df['predicted_risk'])
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic')
    ax.legend(loc="lower right")
    st.pyplot(fig)

elif sidebar_option == "Support Recommendations":
    st.title("Support Recommendations")


    def recommend_support(row):
        if row['predicted_risk'] == 1:
            recs = []
            if row['sentiment_score'] < -0.3:
                recs.append("Offer mental health counseling")
            if row['self_reported_stress'] > 7:
                recs.append("Suggest stress management workshops")
            if row['late_night_activity'] == 1:
                recs.append("Encourage better work-life balance")
            if row['response_delay_minutes'] > 30:
                recs.append("Schedule check-ins with team lead")
            return "; ".join(recs)
        else:
            return "No immediate action needed."


    df['support_recommendations'] = df.apply(recommend_support, axis=1)

    st.write("### Support Recommendations for Workers At Risk")
    st.dataframe(df[['avg_daily_hours', 'sentiment_score', 'self_reported_stress', 'support_recommendations']].head())

    # Option to download updated data
    st.download_button("Download Updated Data", df.to_csv(index=False), "remote_worker_addiction_detection.csv",
                       "text/csv")

# Footer
st.sidebar.write("Created by [Your Name] | Research Paper on Remote Worker Addiction Detection")
