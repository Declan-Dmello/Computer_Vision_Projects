"""
AI-Driven Detection and Support for Hidden Addiction Patterns in Remote Workers
Streamlit Interface
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os
import warnings
import io
import base64
from datetime import datetime, timedelta

# Import model components from the original script
# In a real application, you would import these from the original file
# Here we'll recreate the necessary components
RISK_CATEGORIES = ['substance_use', 'digital_overuse', 'process_addiction', 'no_risk']
MODALITIES = ['text', 'temporal', 'biometric']

# Add page configuration and title
st.set_page_config(
    page_title="AI-Driven Addiction Detection System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #4285F4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #34A853;
        margin-bottom: 1rem;
    }
    .card {
        padding: 1.5rem;
        border-radius: 0.5rem;
        background-color: #f8f9fa;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    .risk-high {
        color: #EA4335;
        font-weight: bold;
    }
    .risk-medium {
        color: #FBBC05;
        font-weight: bold;
    }
    .risk-low {
        color: #34A853;
        font-weight: bold;
    }
    .risk-none {
        color: #4285F4;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# Placeholder for model loading in a real application
def load_model():
    # This would load the trained model
    # For demo purposes, we'll create a simple predictor
    class SimplePredictor:
        def __init__(self):
            pass

        def predict(self, inputs):
            # Generate a random prediction for demonstration
            text_input = inputs.get('text', [''])[0].lower()

            # Simple keyword matching for demo purposes
            if any(word in text_input for word in ["tired", "foggy", "off", "struggling"]):
                category = 0  # substance_use
                score = np.random.uniform(0.6, 0.9)
            elif any(word in text_input for word in ["checking", "scrolling", "online", "email", "phone"]):
                category = 1  # digital_overuse
                score = np.random.uniform(0.7, 0.95)
            elif any(word in text_input for word in ["obsessed", "can't stop", "loop", "compulsive"]):
                category = 2  # process_addiction
                score = np.random.uniform(0.65, 0.9)
            else:
                category = 3  # no_risk
                score = np.random.uniform(0.5, 0.8)

            return category, score

    return SimplePredictor()


# Placeholder for explainer in a real application
class DemoExplainer:
    def explain_prediction(self, inputs, prediction, num_features=5):
        category = RISK_CATEGORIES[prediction]
        explanations = {
            "risk_category": category,
            "top_factors": [],
            "contributing_modalities": {}
        }

        # Demo modality contributions
        if 'text' in inputs:
            modality_contributions = {"text": 0.4, "temporal": 0.35, "biometric": 0.25}
        else:
            modality_contributions = {"temporal": 0.6, "biometric": 0.4}

        explanations["contributing_modalities"] = modality_contributions

        # Demo top factors based on category
        if category == "substance_use":
            explanations["top_factors"] = [
                {"feature": "irregular_work_hours", "contribution": 0.32},
                {"feature": "unusual_break_patterns", "contribution": 0.28},
                {"feature": "early_morning_absence", "contribution": 0.21},
                {"feature": "communication_delays", "contribution": 0.15},
                {"feature": "sentiment_fluctuation", "contribution": 0.04}
            ]
        elif category == "digital_overuse":
            explanations["top_factors"] = [
                {"feature": "after_hours_messaging", "contribution": 0.36},
                {"feature": "continuous_session_duration", "contribution": 0.29},
                {"feature": "minimal_breaks", "contribution": 0.19},
                {"feature": "message_frequency_increase", "contribution": 0.12},
                {"feature": "weekend_work_patterns", "contribution": 0.04}
            ]
        elif category == "process_addiction":
            explanations["top_factors"] = [
                {"feature": "repetitive_task_patterns", "contribution": 0.34},
                {"feature": "unusual_activity_spikes", "contribution": 0.27},
                {"feature": "erratic_focus_shifts", "contribution": 0.20},
                {"feature": "late_night_activity", "contribution": 0.15},
                {"feature": "communication_content_shifts", "contribution": 0.04}
            ]
        else:  # no_risk
            explanations["top_factors"] = [
                {"feature": "regular_work_hours", "contribution": 0.30},
                {"feature": "consistent_break_patterns", "contribution": 0.25},
                {"feature": "balanced_communication", "contribution": 0.20},
                {"feature": "positive_sentiment", "contribution": 0.15},
                {"feature": "work_life_boundary", "contribution": 0.10}
            ]

        return explanations


# Demo intervention system
class DemoInterventionSystem:
    def __init__(self):
        self.risk_thresholds = {"level_1": 0.3, "level_2": 0.6, "level_3": 0.8}

    def get_intervention_level(self, risk_score):
        if risk_score >= self.risk_thresholds["level_3"]:
            return 3
        elif risk_score >= self.risk_thresholds["level_2"]:
            return 2
        elif risk_score >= self.risk_thresholds["level_1"]:
            return 1
        else:
            return 0

    def generate_intervention(self, user_id, risk_score, risk_category):
        level = self.get_intervention_level(risk_score)

        if level == 1:
            return self._level1_intervention(risk_category)
        elif level == 2:
            return self._level2_intervention(risk_category)
        elif level == 3:
            return self._level3_intervention(risk_category)
        else:
            return None

    def _level1_intervention(self, risk_category):
        interventions = {
            "substance_use": {"dashboard": "work_life_balance",
                              "insights": ["work_hour_distribution", "stress_patterns"]},
            "digital_overuse": {"dashboard": "digital_usage_patterns",
                                "insights": ["screen_time_analysis", "after_hours_communication"]},
            "process_addiction": {"dashboard": "behavioral_patterns",
                                  "insights": ["task_switching_frequency", "work_session_duration"]},
            "no_risk": {"dashboard": "wellness_tracker", "insights": ["positive_habits", "productivity_patterns"]}
        }
        return interventions.get(risk_category, {})

    def _level2_intervention(self, risk_category):
        interventions = {
            "substance_use": {"programs": ["stress_reduction_program", "sleep_improvement_plan"],
                              "resources": ["mindfulness_exercises", "anonymous_peer_support"]},
            "digital_overuse": {"programs": ["digital_detox_plan", "boundary_setting_workshop"],
                                "resources": ["focus_techniques", "notification_management"]},
            "process_addiction": {"programs": ["impulse_control_techniques", "habit_replacement_strategies"],
                                  "resources": ["behavioral_awareness_tools", "routine_restructuring"]},
            "no_risk": {"programs": ["wellness_maintenance", "preventive_education"],
                        "resources": ["habit_optimization", "work_efficiency_tools"]}
        }
        return interventions.get(risk_category, {})

    def _level3_intervention(self, risk_category):
        interventions = {
            "substance_use": {"referral_type": "substance_use_specialist", "crisis_support": True,
                              "follow_up_schedule": "weekly"},
            "digital_overuse": {"referral_type": "digital_behavior_therapist", "crisis_support": False,
                                "follow_up_schedule": "bi-weekly"},
            "process_addiction": {"referral_type": "behavioral_addiction_specialist", "crisis_support": True,
                                  "follow_up_schedule": "weekly"},
            "no_risk": {"referral_type": None, "crisis_support": False, "follow_up_schedule": None}
        }
        return interventions.get(risk_category, {})


# Generate synthetic temporal data for visualization
def generate_temporal_data(risk_category, days=7):
    dates = [(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days - 1, -1, -1)]
    hours = np.zeros((days, 24))

    if risk_category == "substance_use":
        # Irregular patterns
        for d in range(days):
            for h in range(24):
                if 9 <= h <= 17:  # Work hours
                    if np.random.rand() < 0.6:  # Missing work randomly
                        hours[d, h] = np.random.uniform(0.1, 0.4)
                    else:
                        hours[d, h] = np.random.uniform(0.7, 1.0)
                elif 1 <= h <= 4:  # Late night
                    hours[d, h] = np.random.uniform(0.6, 0.9)
                else:
                    hours[d, h] = np.random.uniform(0.1, 0.3)

    elif risk_category == "digital_overuse":
        # Constant usage
        for d in range(days):
            for h in range(24):
                if 8 <= h <= 23:  # Extended hours
                    hours[d, h] = np.random.uniform(0.7, 1.0)
                else:
                    hours[d, h] = np.random.uniform(0.3, 0.6)

    elif risk_category == "process_addiction":
        # Compulsive patterns
        for d in range(days):
            for h in range(24):
                if h % 3 == 0:  # Every 3 hours
                    hours[d, h] = np.random.uniform(0.8, 1.0)
                else:
                    hours[d, h] = np.random.uniform(0.2, 0.4)

    else:  # no_risk
        # Healthy patterns
        for d in range(days):
            for h in range(24):
                if 9 <= h <= 17:  # Work hours
                    hours[d, h] = np.random.uniform(0.6, 0.9)
                elif 22 <= h or h <= 6:  # Sleep hours
                    hours[d, h] = np.random.uniform(0.0, 0.2)
                else:
                    hours[d, h] = np.random.uniform(0.3, 0.5)

    # Create a dataframe
    df_list = []
    for d in range(days):
        for h in range(24):
            df_list.append({
                "date": dates[d],
                "hour": h,
                "activity": hours[d, h]
            })

    return pd.DataFrame(df_list)


# Create heatmap
def create_heatmap(df, title="Activity Heatmap"):
    pivot_df = df.pivot(index="date", columns="hour", values="activity")
    plt.figure(figsize=(12, 4))
    sns.heatmap(pivot_df, cmap="YlOrRd", vmin=0, vmax=1)
    plt.title(title)
    plt.xlabel("Hour of Day")
    plt.ylabel("Date")

    # Convert plot to image
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close()
    return buf


# Create bar chart for explanation factors
def create_factors_chart(factors):
    features = [factor["feature"].replace("_", " ").title() for factor in factors]
    contributions = [factor["contribution"] for factor in factors]

    plt.figure(figsize=(10, 5))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(features)))
    plt.barh(features, contributions, color=colors)
    plt.xlabel("Contribution")
    plt.title("Top Contributing Factors")
    plt.xlim(0, 0.5)
    plt.grid(axis="x", linestyle="--", alpha=0.6)

    # Convert plot to image
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close()
    return buf


# Create pie chart for modality contributions
def create_modality_chart(modality_contributions):
    labels = list(modality_contributions.keys())
    values = list(modality_contributions.values())

    plt.figure(figsize=(6, 6))
    colors = ['#4285F4', '#34A853', '#FBBC05']
    plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
    plt.title("Contributing Data Sources")
    plt.axis('equal')

    # Convert plot to image
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close()
    return buf


# Function to convert image buffer to HTML
def get_image_base64(buf):
    img_str = base64.b64encode(buf.getvalue()).decode()
    return f'<img src="data:image/png;base64,{img_str}" style="width:100%">'


# Create intervention display
def display_intervention(intervention, level):
    if intervention is None:
        return st.info("No intervention needed at this time.")

    if level == 1:
        with st.expander("Level 1 Intervention: Awareness & Monitoring", expanded=True):
            st.write(f"**Dashboard Recommendation:** {intervention['dashboard'].replace('_', ' ').title()}")
            st.write("**Key Insights:**")
            for insight in intervention["insights"]:
                st.write(f"- {insight.replace('_', ' ').title()}")

    elif level == 2:
        with st.expander("Level 2 Intervention: Self-Help Programs", expanded=True):
            st.write("**Recommended Programs:**")
            for program in intervention["programs"]:
                st.write(f"- {program.replace('_', ' ').title()}")
            st.write("**Support Resources:**")
            for resource in intervention["resources"]:
                st.write(f"- {resource.replace('_', ' ').title()}")

    elif level == 3:
        with st.expander("Level 3 Intervention: Professional Support", expanded=True):
            st.write(
                f"**Referral Type:** {intervention['referral_type'].replace('_', ' ').title() if intervention['referral_type'] else 'None'}")
            st.write(f"**Crisis Support:** {'Available' if intervention['crisis_support'] else 'Not Required'}")
            st.write(
                f"**Follow-up Schedule:** {intervention['follow_up_schedule'].title() if intervention['follow_up_schedule'] else 'None'}")


# Main function
def main():
    # Sidebar
    with st.sidebar:
        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a3/NASA_Worm_logo.svg/1200px-NASA_Worm_logo.svg.png",
            width=150)
        st.title("RemoSense AI")
        st.markdown("## Addiction Pattern Detection")

        st.markdown("### User Settings")
        user_id = st.text_input("User ID", "demo_user_123")

        st.markdown("### Data Consent")
        st.write("Select which data sources you allow the system to access:")
        consent_work = st.checkbox("Work Patterns", value=True)
        consent_communication = st.checkbox("Communication Metadata", value=True)
        consent_sentiment = st.checkbox("Sentiment Analysis", value=True)
        consent_biometrics = st.checkbox("Biometric Data", value=False)

        st.markdown("### Intervention Consent")
        st.write("Select which intervention levels you allow:")
        consent_lvl1 = st.checkbox("Level 1: Monitoring & Insights", value=True)
        consent_lvl2 = st.checkbox("Level 2: Self-Help Resources", value=True)
        consent_lvl3 = st.checkbox("Level 3: Professional Support", value=False)

        st.markdown("### Demo Actions")
        run_assessment = st.button("Run New Assessment", type="primary")

        st.markdown("---")
        st.markdown("This is a demo application. No real data is processed.")

    # Main area
    st.markdown('<h1 class="main-header">RemoSense AI - Wellbeing Analytics Platform</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p style="text-align: center">AI-Driven Detection and Support for Hidden Addiction Patterns in Remote Workers</p>',
        unsafe_allow_html=True)

    # Initialize session state
    if 'prediction_made' not in st.session_state:
        st.session_state.prediction_made = False
    if 'risk_category' not in st.session_state:
        st.session_state.risk_category = None
    if 'risk_score' not in st.session_state:
        st.session_state.risk_score = 0.0
    if 'explanations' not in st.session_state:
        st.session_state.explanations = None
    if 'intervention' not in st.session_state:
        st.session_state.intervention = None
    if 'intervention_level' not in st.session_state:
        st.session_state.intervention_level = 0

    # Input section
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<h2 class="sub-header">Worker Data Input</h2>', unsafe_allow_html=True)

    tabs = st.tabs(["Text Input", "Activity Data", "Biometric Data"])

    with tabs[0]:
        text_input = st.text_area(
            "Recent communications or self-reports:",
            "I've been feeling focused and productive this week. Maintaining good work-life balance.",
            height=100
        )

    with tabs[1]:
        st.write("Upload activity data (CSV) or use the demo data:")
        activity_file = st.file_uploader("Upload activity time series", type=["csv"])
        use_demo_activity = st.checkbox("Use demo activity data", value=True)

    with tabs[2]:
        st.write("Upload biometric data (CSV) or use the demo data:")
        biometric_file = st.file_uploader("Upload biometric signals", type=["csv"])
        use_demo_biometric = st.checkbox("Use demo biometric data", value=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Process assessment on button click or if prediction already made
    if run_assessment or st.session_state.prediction_made:
        with st.spinner("Processing data and generating assessment..."):
            # Load model (in real app) or use demo predictor
            model = load_model()
            explainer = DemoExplainer()
            intervention_system = DemoInterventionSystem()

            # Get inputs
            if not st.session_state.prediction_made or run_assessment:
                inputs = {'text': [text_input]}

                # Make prediction
                prediction, score = model.predict(inputs)

                # Store in session state
                st.session_state.prediction_made = True
                st.session_state.risk_category = RISK_CATEGORIES[prediction]
                st.session_state.risk_score = score

                # Generate explanations
                st.session_state.explanations = explainer.explain_prediction(inputs, prediction)

                # Generate intervention
                intervention = intervention_system.generate_intervention(
                    user_id,
                    st.session_state.risk_score,
                    st.session_state.risk_category
                )
                st.session_state.intervention = intervention
                st.session_state.intervention_level = intervention_system.get_intervention_level(
                    st.session_state.risk_score)

            # Display results
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<h2 class="sub-header">Risk Assessment Results</h2>', unsafe_allow_html=True)

            # Risk score display
            col1, col2 = st.columns([1, 3])
            with col1:
                if st.session_state.risk_score >= 0.8:
                    st.markdown(f'<h1 class="risk-high">{st.session_state.risk_score:.2f}</h1>', unsafe_allow_html=True)
                    risk_class = "High Risk"
                elif st.session_state.risk_score >= 0.6:
                    st.markdown(f'<h1 class="risk-medium">{st.session_state.risk_score:.2f}</h1>',
                                unsafe_allow_html=True)
                    risk_class = "Medium Risk"
                elif st.session_state.risk_score >= 0.3:
                    st.markdown(f'<h1 class="risk-low">{st.session_state.risk_score:.2f}</h1>', unsafe_allow_html=True)
                    risk_class = "Low Risk"
                else:
                    st.markdown(f'<h1 class="risk-none">{st.session_state.risk_score:.2f}</h1>', unsafe_allow_html=True)
                    risk_class = "No Risk"

                st.markdown(f"<p><b>Category:</b> {st.session_state.risk_category.replace('_', ' ').title()}</p>",
                            unsafe_allow_html=True)
                st.markdown(f"<p><b>Classification:</b> {risk_class}</p>", unsafe_allow_html=True)

            with col2:
                # Create gauge chart for risk score
                fig, ax = plt.subplots(figsize=(8, 2))

                # Create a simple gauge
                ax.barh(0, 1, height=0.4, color='lightgray')
                ax.barh(0, st.session_state.risk_score, height=0.4,
                        color='green' if st.session_state.risk_score < 0.3 else
                        'orange' if st.session_state.risk_score < 0.6 else
                        'red' if st.session_state.risk_score < 0.8 else
                        'darkred')

                # Add markers
                for score in [0.3, 0.6, 0.8]:
                    ax.axvline(x=score, color='gray', linestyle='--', alpha=0.7)

                ax.set_xlim(0, 1)
                ax.set_ylim(-0.5, 0.5)
                ax.set_yticks([])
                ax.set_xticks([0, 0.3, 0.6, 0.8, 1])
                ax.set_xticklabels(['0', '0.3', '0.6', '0.8', '1'])
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_visible(False)
                ax.set_title('Risk Score')

                st.pyplot(fig)

            st.markdown('</div>', unsafe_allow_html=True)

            # Explanation section
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<h2 class="sub-header">Risk Factors Analysis</h2>', unsafe_allow_html=True)

            col1, col2 = st.columns([3, 2])

            with col1:
                # Top factors chart
                factors_buf = create_factors_chart(st.session_state.explanations["top_factors"])
                st.markdown(get_image_base64(factors_buf), unsafe_allow_html=True)

            with col2:
                # Modality contributions pie chart
                modality_buf = create_modality_chart(st.session_state.explanations["contributing_modalities"])
                st.markdown(get_image_base64(modality_buf), unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

            # Temporal patterns visualization
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<h2 class="sub-header">Activity Patterns</h2>', unsafe_allow_html=True)

            # Generate temporal data based on the risk category
            temporal_df = generate_temporal_data(st.session_state.risk_category)
            heatmap_buf = create_heatmap(temporal_df, "Weekly Activity Patterns")
            st.markdown(get_image_base64(heatmap_buf), unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

            # Intervention recommendations
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<h2 class="sub-header">Intervention Recommendations</h2>', unsafe_allow_html=True)

            display_intervention(st.session_state.intervention, st.session_state.intervention_level)

            st.markdown('</div>', unsafe_allow_html=True)
    else:
        # Initial state
        st.info("Enter data and click 'Run New Assessment' to generate insights.")


if __name__ == "__main__":
    main()