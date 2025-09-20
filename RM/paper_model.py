import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, Model
import shap
import plotly.express as px
import plotly.graph_objects as go
import os

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Set random seed
np.random.seed(42)
tf.random.set_seed(42)

# Load and preprocess dataset
@st.cache_data
def load_data():
    # Assume dataset is in CSV format; replace with actual file path
    df = pd.read_csv(r'C:\Users\decla\PycharmProjects\pythonProject2\data\Impact_of_Remote_Work_on_Mental_Health.csv')  # Update with your dataset path

    # Encode categorical variables
    df['Stress_Level'] = df['Stress_Level'].map({'Low': 0, 'Medium': 1, 'High': 2})
    df['Mental_Health_Condition'] = df['Mental_Health_Condition'].map({
        'None': 0, 'Anxiety': 1, 'Depression': 2, 'Other': 1
    })
    df['Satisfaction_with_Remote_Work'] = df['Satisfaction_with_Remote_Work'].map({
        'Satisfied': 2, 'Neutral': 1, 'Unsatisfied': 0
    })
    df['Work_Location'] = df['Work_Location'].map({'Remote': 2, 'Hybrid': 1, 'Onsite': 0})

    # Simulate addiction risk
    df['Risk'] = ((df['Stress_Level'] >= 2) |
                  (df['Mental_Health_Condition'] >= 1) |
                  (df['Social_Isolation_Rating'] >= 4) |
                  (df['Satisfaction_with_Remote_Work'] == 0)).astype(int)
    df['Risk'] = df['Risk'] + np.random.normal(0, 0.1, len(df)) > 0.5
    df['Risk'] = df['Risk'].astype(int)

    # Simulate temporal work patterns [n_samples, 7, 2] (login time, duration)
    n_samples = len(df)
    work_patterns = np.zeros((n_samples, 7, 2))
    for i in range(n_samples):
        if df['Risk'].iloc[i] == 0:
            base_time = np.random.normal(9, 0.5)
            work_patterns[i, :, 0] = base_time + np.random.normal(0, 0.1, 7)
            work_patterns[i, :, 1] = np.random.normal(8, 0.5, 7)
        else:
            work_patterns[i, :, 0] = np.random.normal(9, 2, 7)
            work_patterns[i, :, 1] = np.random.normal(6, 1.5, 7)

    # Simulate biometrics [n_samples, 3] (hrv, eda, activity)
    biometrics = np.stack([
        np.where(df['Risk'] == 0, np.random.normal(60, 10, n_samples), np.random.normal(40, 10, n_samples)),
        np.where(df['Risk'] == 0, np.random.normal(0, 1, n_samples), np.random.normal(2, 1, n_samples)),
        np.where(df['Risk'] == 0, np.random.normal(10000, 2000, n_samples), np.random.normal(5000, 3000, n_samples))
    ], axis=1)

    # Apply differential privacy noise
    epsilon = 2.4
    delta = 1e-5
    sensitivity = 1.0
    sigma = np.sqrt(2 * np.log(1.25 / delta)) * sensitivity / epsilon
    work_patterns += np.random.normal(0, sigma, work_patterns.shape)
    biometrics += np.random.normal(0, sigma, biometrics.shape)
    for col in ['Stress_Level', 'Social_Isolation_Rating', 'Satisfaction_with_Remote_Work']:
        df[col] += np.random.normal(0, sigma, n_samples)

    return df, work_patterns, biometrics

# Lightweight Transformer Layer
def transformer_encoder(inputs, num_heads=2, ff_dim=32, dropout=0.1):
    attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=inputs.shape[-1])(inputs, inputs)
    attn_output = layers.Dropout(dropout)(attn_output)
    out1 = layers.LayerNormalization(epsilon=1e-6)(inputs + attn_output)
    ffn_output = layers.Dense(ff_dim, activation="relu")(out1)
    ffn_output = layers.Dense(inputs.shape[-1])(ffn_output)
    ffn_output = layers.Dropout(dropout)(ffn_output)
    return layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)

# Build multimodal model
def build_model():
    input_work = layers.Input(shape=(7, 2))
    input_self = layers.Input(shape=(3,))
    input_bio = layers.Input(shape=(3,))

    work_encoded = transformer_encoder(input_work)
    work_flat = layers.GlobalAveragePooling1D()(work_encoded)
    self_encoded = layers.Dense(6, activation='relu')(input_self)
    bio_encoded = layers.Dense(6, activation='relu')(input_bio)

    all_encoded = layers.Concatenate()([work_flat, self_encoded, bio_encoded])
    attention = layers.Dense(all_encoded.shape[-1], activation='softmax')(all_encoded)
    fused = layers.Multiply()([all_encoded, attention])

    output = layers.Dense(16, activation='relu')(fused)
    output = layers.Dropout(0.2)(output)
    output = layers.Dense(1, activation='sigmoid')(output)

    model = Model(inputs=[input_work, input_self, input_bio], outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Simulate federated learning
def federated_simulation(data_list, y, n_clients=3):
    client_size = len(y) // n_clients
    client_models = []
    for i in range(n_clients):
        start = i * client_size
        end = (i + 1) * client_size if i < n_clients - 1 else len(y)
        client_data = [d[start:end] for d in data_list]
        client_y = y[start:end]
        model = build_model()
        model.fit(client_data, client_y, epochs=5, batch_size=32, verbose=0)
        client_models.append(model)
    return client_models

# Aggregate client models
def aggregate_models(client_models):
    weights = [model.get_weights() for model in client_models]
    avg_weights = [np.mean([w[i] for w in weights], axis=0) for i in range(len(weights[0]))]
    global_model = build_model()
    global_model.set_weights(avg_weights)
    return global_model

# Calculate metrics
def calculate_metrics(y_true, y_pred):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'AUC-ROC': roc_auc_score(y_true, y_pred)
    }

# Main execution
st.title("AI-Driven Addiction Detection in Remote Workers")
st.markdown("""
This dashboard validates the multimodal AI framework from the paper *AI-Driven Detection and Support for Hidden Addiction Patterns in Remote Workers* using a synthetic dataset.
""")

# Load data
df, work_patterns, biometrics = load_data()
self_reports = df[['Stress_Level', 'Social_Isolation_Rating', 'Satisfaction_with_Remote_Work']].values
y = df['Risk'].values

# Split data
train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)
train_data = [work_patterns[train_idx], self_reports[train_idx], biometrics[train_idx]]
test_data = [work_patterns[test_idx], self_reports[test_idx], biometrics[test_idx]]
y_train, y_test = y[train_idx], y[test_idx]

# Train and evaluate
client_models = federated_simulation(train_data, y_train)
global_model = aggregate_models(client_models)
y_pred = (global_model.predict(test_data) > 0.5).astype(int).flatten()
metrics = calculate_metrics(y_test, y_pred)

# SHAP explainability
background_work = work_patterns[train_idx][:100].reshape(100, -1)
background_self = self_reports[train_idx][:100]
background_bio = biometrics[train_idx][:100]
background = np.concatenate([background_work, background_self, background_bio], axis=1)

test_work = work_patterns[test_idx][:10].reshape(10, -1)
test_self = self_reports[test_idx][:10]
test_bio = biometrics[test_idx][:10]
test_concat = np.concatenate([test_work, test_self, test_bio], axis=1)

def model_predict(concatenated_input):
    work_flat = concatenated_input[:, :14]
    work = work_flat.reshape(-1, 7, 2)
    self_rep = concatenated_input[:, 14:17]
    bio = concatenated_input[:, 17:20]
    return global_model.predict([work, self_rep, bio], verbose=0).flatten()

explainer = shap.KernelExplainer(model_predict, background)
shap_values = explainer.shap_values(test_concat)

feature_names = (
    [f"work_day{i+1}_login" for i in range(7)] +
    [f"work_day{i+1}_duration" for i in range(7)] +
    ["stress_level", "social_isolation", "remote_satisfaction",
     "bio_hrv", "bio_eda", "bio_activity"]
)
shap_df = pd.DataFrame({
    'Feature': feature_names,
    'Mean_SHAP': np.mean(np.abs(shap_values[0]), axis=0)
})

# Visualizations
st.header("Detection Performance")
metrics_df = pd.DataFrame(metrics, index=['Global Model']) * 100
fig_metrics = go.Figure(
    data=[go.Bar(x=metrics_df.columns, y=metrics_df.iloc[0], text=metrics_df.iloc[0].round(1), textposition='auto')])
fig_metrics.update_layout(title="Global Model Performance", yaxis_title="Percentage (%)", height=400)
st.plotly_chart(fig_metrics)

st.header("Intervention Engagement")
intervention_df = pd.DataFrame(
    {'Level': ['Self-Awareness', 'Proactive Support', 'Professional Care'], 'Engagement Rate': [78, 53, 37]})
fig_intervention = px.bar(intervention_df, x='Level', y='Engagement Rate',
                          text=intervention_df['Engagement Rate'].astype(str) + '%',
                          title="Intervention Engagement Rates")
fig_intervention.update_traces(textposition='auto')
st.plotly_chart(fig_intervention)

st.header("User Perceptions and Privacy")
col1, col2 = st.columns(2)
with col1:
    privacy_df = pd.DataFrame({'Perception': ['Comfortable', 'Data Retention Concern', 'Employer Access Concern'],
                               'Percentage': [76, 42, 51]})
    fig_privacy = px.pie(privacy_df, names='Perception', values='Percentage', title="Privacy Attitudes")
    st.plotly_chart(fig_privacy)
with col2:
    ethical_df = pd.DataFrame(
        {'Perception': ['Balanced', 'Respects Autonomy', 'Approves Choice'], 'Percentage': [79, 68, 86]})
    fig_ethical = px.pie(ethical_df, names='Perception', values='Percentage', title="Ethical Perceptions")
    st.plotly_chart(fig_ethical)

st.header("Explainable AI: Feature Importance")
fig_shap = px.bar(shap_df, x='Feature', y='Mean_SHAP', title="Feature Importance (Mean |SHAP Value|)",
                  labels={'x': 'Feature', 'y': 'Mean |SHAP|'})
fig_shap.update_layout(xaxis={'tickangle': 45}, height=500)
st.plotly_chart(fig_shap)

st.markdown(
    "*Note*: This implementation uses synthetic data to simulate the paper's findings, with federated learning and differential privacy applied.")