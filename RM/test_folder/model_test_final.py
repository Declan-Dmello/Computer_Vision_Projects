"""
AI-Driven Detection and Support for Hidden Addiction Patterns in Remote Workers
Core implementation of the mhGPT-based multimodal architecture with privacy safeguards
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd
from typing import Dict, List, Tuple, Optional

# Constants
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODALITIES = ['text', 'temporal', 'biometric']
RISK_CATEGORIES = ['substance_use', 'digital_overuse', 'process_addiction', 'no_risk']


class ModalityEncoder(nn.Module):
    """Base class for modality-specific encoders"""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x):
        raise NotImplementedError("Subclasses must implement forward method")


class TextEncoder(ModalityEncoder):
    """Lightweight BERT variant for encoding communication patterns"""

    def __init__(self, model_name: str = "microsoft/deberta-v3-small", embedding_dim: int = 384):
        super().__init__(embedding_dim)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.projection = nn.Linear(self.encoder.config.hidden_size, embedding_dim)

    def forward(self, texts: List[str]):
        encoded = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
        outputs = self.encoder(**encoded)
        # Use CLS token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_output)


class TemporalEncoder(ModalityEncoder):
    """Custom time-series transformer for encoding work patterns"""

    def __init__(self, input_dim: int = 24, embedding_dim: int = 384, num_heads: int = 4,
                 num_layers: int = 3, window_size: int = 168):
        super().__init__(embedding_dim)
        self.window_size = window_size
        self.input_projection = nn.Linear(input_dim, embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, time_series: torch.Tensor):
        # time_series shape: [batch_size, seq_len (window_size), features]
        x = self.input_projection(time_series)

        # Create attention mask for temporal data (no padding masking required here)
        mask = None

        # Pass through transformer
        output = self.transformer_encoder(x, mask)

        # Global pooling across time dimension
        return torch.mean(output, dim=1)


class BiometricEncoder(ModalityEncoder):
    """1D-CNN network for encoding biometric signals"""

    def __init__(self, input_channels: int = 4, embedding_dim: int = 384):
        super().__init__(embedding_dim)
        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, embedding_dim)

    def forward(self, signals: torch.Tensor):
        # signals shape: [batch_size, channels, time_steps]
        x = F.relu(self.conv1(signals))
        x = F.max_pool1d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool1d(x, 2)
        x = F.relu(self.conv3(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


class GatedMultimodalUnit(nn.Module):
    """Gated Multimodal Unit for cross-modal fusion"""

    def __init__(self, embedding_dim: int = 384):
        super().__init__()
        # One gate for each modality
        self.gates = nn.ModuleDict({
            modality: nn.Linear(embedding_dim * len(MODALITIES), embedding_dim)
            for modality in MODALITIES
        })
        self.fusion = nn.Linear(embedding_dim * len(MODALITIES), embedding_dim)

    def forward(self, embeddings: Dict[str, torch.Tensor]):
        # Concatenate all embeddings
        concat_emb = torch.cat([embeddings[mod] for mod in MODALITIES], dim=1)

        # Compute gate values for each modality
        gate_values = {mod: torch.sigmoid(self.gates[mod](concat_emb)) for mod in MODALITIES}

        # Gated embeddings
        gated_embeddings = [gate_values[mod] * embeddings[mod] for mod in MODALITIES]

        # Fusion
        gated_concat = torch.cat(gated_embeddings, dim=1)
        return self.fusion(gated_concat)


class AdaptedMhGPT(nn.Module):
    """Adapted mhGPT model for addiction detection in remote workers"""

    def __init__(self, embedding_dim: int = 384, num_classes: int = len(RISK_CATEGORIES)):
        super().__init__()

        # Modality-specific encoders
        self.encoders = nn.ModuleDict({
            'text': TextEncoder(embedding_dim=embedding_dim),
            'temporal': TemporalEncoder(embedding_dim=embedding_dim),
            'biometric': BiometricEncoder(embedding_dim=embedding_dim)
        })

        # Cross-modal fusion module
        self.fusion = GatedMultimodalUnit(embedding_dim=embedding_dim)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, num_classes)
        )

    def forward(self, inputs: Dict[str, torch.Tensor]):
        """
        Forward pass with multi-modal inputs

        Args:
            inputs: Dictionary containing inputs for each modality
                - 'text': List of text communications
                - 'temporal': Work pattern time series [batch_size, seq_len, features]
                - 'biometric': Biometric signals [batch_size, channels, time_steps]
        """
        # Encode each modality
        embeddings = {}
        for modality, encoder in self.encoders.items():
            if modality in inputs and inputs[modality] is not None:
                embeddings[modality] = encoder(inputs[modality])
            else:
                # If a modality is missing, create zero tensor
                batch_size = next(iter(inputs.values())).shape[0]
                embeddings[modality] = torch.zeros(batch_size, encoder.embedding_dim).to(DEVICE)

        # Fuse modalities
        fused = self.fusion(embeddings)

        # Classify
        logits = self.classifier(fused)
        return logits


# Federated Learning Implementation
class FederatedMhGPT:
    """Privacy-preserving federated learning implementation"""

    def __init__(self, global_model, learning_rate=0.001, epsilon=2.4):
        self.global_model = global_model
        self.client_models = {}
        self.learning_rate = learning_rate
        self.epsilon = epsilon  # Differential privacy parameter

    def initialize_client(self, client_id):
        """Create a new client model by copying the global model"""
        self.client_models[client_id] = type(self.global_model)()
        self.client_models[client_id].load_state_dict(self.global_model.state_dict())
        return self.client_models[client_id]

    def train_client(self, client_id, dataloader, epochs=1):
        """Train a client model on local data"""
        model = self.client_models[client_id]
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            for batch in dataloader:
                inputs = {k: v.to(DEVICE) for k, v in batch.items() if k != 'label'}
                labels = batch['label'].to(DEVICE)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        return model.state_dict()

    def add_noise(self, model_update, sensitivity=1.0):
        """Add differential privacy noise to model updates"""
        noised_update = {}
        for name, param in model_update.items():
            if param.requires_grad:
                # Calculate the noise scale based on sensitivity and epsilon
                noise_scale = sensitivity / self.epsilon
                noise = torch.normal(
                    mean=0,
                    std=noise_scale,
                    size=param.size(),
                    device=param.device
                )
                noised_update[name] = param + noise
            else:
                noised_update[name] = param
        return noised_update

    def aggregate_updates(self, client_updates):
        """Aggregate client updates with differential privacy"""

        # Add noise to each client update for differential privacy
        noised_updates = [self.add_noise(update) for update in client_updates]

        # Simple averaging of model parameters
        aggregated_dict = {}
        for name, param in self.global_model.state_dict().items():
            if param.requires_grad:
                # Average the parameters across clients
                aggregated_dict[name] = torch.stack(
                    [updates[name] for updates in noised_updates]
                ).mean(dim=0)
            else:
                # Non-trainable parameters remain unchanged
                aggregated_dict[name] = param

        # Update the global model
        self.global_model.load_state_dict(aggregated_dict)
        return self.global_model


# Dynamic Consent Management
class DynamicConsentManager:
    """Manages user permissions for data collection and model training"""

    def __init__(self):
        self.user_permissions = {}
        self.consent_categories = [
            "work_patterns", "communication_metadata", "sentiment_analysis",
            "self_reports", "biometrics", "intervention_level_1",
            "intervention_level_2", "intervention_level_3"
        ]

    def register_user(self, user_id):
        """Initialize user permissions with all categories opted out"""
        self.user_permissions[user_id] = {category: False for category in self.consent_categories}

    def update_consent(self, user_id, category, consent_given):
        """Update a specific consent category for a user"""
        if user_id in self.user_permissions and category in self.consent_categories:
            self.user_permissions[user_id][category] = consent_given
            return True
        return False

    def check_consent(self, user_id, category):
        """Check if user has consented to a specific category"""
        if user_id in self.user_permissions:
            return self.user_permissions[user_id].get(category, False)
        return False

    def get_all_consents(self, user_id):
        """Get all consent settings for a user"""
        return self.user_permissions.get(user_id, {})

    def delete_user_data(self, user_id):
        """Remove all user consent data"""
        if user_id in self.user_permissions:
            del self.user_permissions[user_id]
            return True
        return False


# Tiered Intervention System
class InterventionSystem:
    """Implements the tiered intervention protocol"""

    def __init__(self, consent_manager):
        self.consent_manager = consent_manager
        self.risk_thresholds = {
            "level_1": 0.3,  # Low risk threshold
            "level_2": 0.6,  # Medium risk threshold
            "level_3": 0.8  # High risk threshold
        }

    def get_intervention_level(self, risk_score):
        """Determine intervention level based on risk score"""
        if risk_score >= self.risk_thresholds["level_3"]:
            return 3
        elif risk_score >= self.risk_thresholds["level_2"]:
            return 2
        elif risk_score >= self.risk_thresholds["level_1"]:
            return 1
        else:
            return 0

    def generate_intervention(self, user_id, risk_score, risk_category):
        """Generate appropriate intervention based on risk level and user consent"""
        level = self.get_intervention_level(risk_score)

        # Check user consent for this intervention level
        if level > 0 and not self.consent_manager.check_consent(
                user_id, f"intervention_level_{level}"
        ):
            # Fall back to highest level user has consented to
            for l in range(level, 0, -1):
                if self.consent_manager.check_consent(user_id, f"intervention_level_{l}"):
                    level = l
                    break
            else:
                # No intervention consent given
                return None

        # Generate interventions based on level
        if level == 1:
            return self._level1_intervention(risk_category)
        elif level == 2:
            return self._level2_intervention(risk_category)
        elif level == 3:
            return self._level3_intervention(risk_category)
        else:
            return None

    def _level1_intervention(self, risk_category):
        """Self-awareness dashboard recommendations"""
        interventions = {
            "substance_use": {
                "dashboard": "work_life_balance",
                "insights": ["work_hour_distribution", "stress_patterns"]
            },
            "digital_overuse": {
                "dashboard": "digital_usage_patterns",
                "insights": ["screen_time_analysis", "after_hours_communication"]
            },
            "process_addiction": {
                "dashboard": "behavioral_patterns",
                "insights": ["task_switching_frequency", "work_session_duration"]
            }
        }
        return interventions.get(risk_category, {})

    def _level2_intervention(self, risk_category):
        """Proactive support recommendations"""
        interventions = {
            "substance_use": {
                "programs": ["stress_reduction_program", "sleep_improvement_plan"],
                "resources": ["mindfulness_exercises", "anonymous_peer_support"]
            },
            "digital_overuse": {
                "programs": ["digital_detox_plan", "boundary_setting_workshop"],
                "resources": ["focus_techniques", "notification_management"]
            },
            "process_addiction": {
                "programs": ["impulse_control_techniques", "habit_replacement_strategies"],
                "resources": ["behavioral_awareness_tools", "routine_restructuring"]
            }
        }
        return interventions.get(risk_category, {})

    def _level3_intervention(self, risk_category):
        """Professional care referrals"""
        interventions = {
            "substance_use": {
                "referral_type": "substance_use_specialist",
                "crisis_support": True,
                "follow_up_schedule": "weekly"
            },
            "digital_overuse": {
                "referral_type": "digital_behavior_therapist",
                "crisis_support": False,
                "follow_up_schedule": "bi-weekly"
            },
            "process_addiction": {
                "referral_type": "behavioral_addiction_specialist",
                "crisis_support": True,
                "follow_up_schedule": "weekly"
            }
        }
        return interventions.get(risk_category, {})


# Explainable AI Components
class ShapExplainer:
    """Provides SHAP value explanations for model predictions"""

    def __init__(self, model):
        self.model = model

    def explain_prediction(self, inputs, prediction, num_features=5):
        """Generate explanation for a prediction using SHAP values"""
        # This is a simplified implementation of SHAP values
        # In practice, you would use the shap library

        explanations = {
            "risk_category": RISK_CATEGORIES[prediction],
            "top_factors": [],
            "contributing_modalities": {}
        }

        # Simulate SHAP values for different modalities
        modality_contributions = {
            "text": 0.4,
            "temporal": 0.35,
            "biometric": 0.25
        }

        # Adjust based on which modalities are available
        available_modalities = [m for m in MODALITIES if m in inputs and inputs[m] is not None]
        if available_modalities:
            total = sum(modality_contributions[m] for m in available_modalities)
            modality_contributions = {
                m: modality_contributions[m] / total for m in available_modalities
            }

        explanations["contributing_modalities"] = modality_contributions

        # Simulate top contributing factors based on risk category
        if RISK_CATEGORIES[prediction] == "substance_use":
            explanations["top_factors"] = [
                {"feature": "irregular_work_hours", "contribution": 0.32},
                {"feature": "unusual_break_patterns", "contribution": 0.28},
                {"feature": "early_morning_absence", "contribution": 0.21},
                {"feature": "communication_delays", "contribution": 0.15},
                {"feature": "sentiment_fluctuation", "contribution": 0.04}
            ]
        elif RISK_CATEGORIES[prediction] == "digital_overuse":
            explanations["top_factors"] = [
                {"feature": "after_hours_messaging", "contribution": 0.36},
                {"feature": "continuous_session_duration", "contribution": 0.29},
                {"feature": "minimal_breaks", "contribution": 0.19},
                {"feature": "message_frequency_increase", "contribution": 0.12},
                {"feature": "weekend_work_patterns", "contribution": 0.04}
            ]
        elif RISK_CATEGORIES[prediction] == "process_addiction":
            explanations["top_factors"] = [
                {"feature": "repetitive_task_patterns", "contribution": 0.34},
                {"feature": "unusual_activity_spikes", "contribution": 0.27},
                {"feature": "erratic_focus_shifts", "contribution": 0.20},
                {"feature": "late_night_activity", "contribution": 0.15},
                {"feature": "communication_content_shifts", "contribution": 0.04}
            ]

        return explanations


def main():
    """Main function to demo model initialization"""
    # Initialize model
    model = AdaptedMhGPT().to(DEVICE)
    print(f"Model initialized with {sum(p.numel() for p in model.parameters())} parameters")

    # Initialize federated learning system
    federated_system = FederatedMhGPT(model)

    # Initialize consent manager
    consent_manager = DynamicConsentManager()

    # Initialize intervention system
    intervention_system = InterventionSystem(consent_manager)

    # Initialize explainer
    explainer = ShapExplainer(model)

    print("AI-Driven Addiction Detection System initialized successfully")


if __name__ == "__main__":
    main()