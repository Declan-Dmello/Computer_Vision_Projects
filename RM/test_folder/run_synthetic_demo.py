import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any

# Constants
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODALITIES = ['text', 'temporal', 'biometric']
RISK_CATEGORIES = ['substance_use', 'digital_overuse', 'process_addiction', 'no_risk']

# ------------------ Model Code ------------------

class ModalityEncoder(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
    def forward(self, x):
        raise NotImplementedError("Subclasses must implement forward method")

class TextEncoder(ModalityEncoder):
    def __init__(self, model_name: str = "microsoft/deberta-v3-small", embedding_dim: int = 384):
        super().__init__(embedding_dim)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.projection = nn.Linear(self.encoder.config.hidden_size, embedding_dim)
        self.encoder.to(DEVICE)
        self.projection.to(DEVICE)
    def forward(self, texts: List[str]):
        encoded = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
        outputs = self.encoder(**encoded)
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_output)

class TemporalEncoder(ModalityEncoder):
    def __init__(self, input_dim: int = 24, embedding_dim: int = 384, num_heads: int = 4, num_layers: int = 3, window_size: int = 168):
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
        x = self.input_projection(time_series)
        mask = None
        output = self.transformer_encoder(x, mask)
        return torch.mean(output, dim=1)

class BiometricEncoder(ModalityEncoder):
    def __init__(self, input_channels: int = 4, embedding_dim: int = 384):
        super().__init__(embedding_dim)
        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, embedding_dim)
    def forward(self, signals: torch.Tensor):
        x = F.relu(self.conv1(signals))
        x = F.max_pool1d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool1d(x, 2)
        x = F.relu(self.conv3(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

class GatedMultimodalUnit(nn.Module):
    def __init__(self, embedding_dim: int = 384):
        super().__init__()
        self.gates = nn.ModuleDict({
            modality: nn.Linear(embedding_dim * len(MODALITIES), embedding_dim)
            for modality in MODALITIES
        })
        self.fusion = nn.Linear(embedding_dim * len(MODALITIES), embedding_dim)
    def forward(self, embeddings: Dict[str, torch.Tensor]):
        concat_emb = torch.cat([embeddings[mod] for mod in MODALITIES], dim=1)
        gate_values = {mod: torch.sigmoid(self.gates[mod](concat_emb)) for mod in MODALITIES}
        gated_embeddings = [gate_values[mod] * embeddings[mod] for mod in MODALITIES]
        gated_concat = torch.cat(gated_embeddings, dim=1)
        return self.fusion(gated_concat)

class AdaptedMhGPT(nn.Module):
    def __init__(self, embedding_dim: int = 384, num_classes: int = len(RISK_CATEGORIES)):
        super().__init__()
        self.encoders = nn.ModuleDict({
            'text': TextEncoder(embedding_dim=embedding_dim),
            'temporal': TemporalEncoder(embedding_dim=embedding_dim),
            'biometric': BiometricEncoder(embedding_dim=embedding_dim)
        })
        self.fusion = GatedMultimodalUnit(embedding_dim=embedding_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, num_classes)
        )
    def forward(self, inputs: Dict[str, Any]):
        embeddings = {}
        batch_size = None
        for modality, encoder in self.encoders.items():
            if modality in inputs and inputs[modality] is not None:
                if modality == "text":
                    embeddings[modality] = encoder(inputs[modality])
                    batch_size = embeddings[modality].shape[0]
                else:
                    embeddings[modality] = encoder(inputs[modality])
                    batch_size = embeddings[modality].shape[0]
            else:
                if batch_size is None:
                    for v in inputs.values():
                        if v is not None:
                            batch_size = v.shape[0] if isinstance(v, torch.Tensor) else len(v)
                            break
                embeddings[modality] = torch.zeros(batch_size, encoder.embedding_dim).to(DEVICE)
        fused = self.fusion(embeddings)
        logits = self.classifier(fused)
        return logits

# ------------------ Dataset and DataLoader ------------------

class SyntheticMhGPTDataset(Dataset):
    """
    Generates synthetic multimodal data for demonstration and testing.
    """
    def __init__(self, num_samples=100):
        self.num_samples = num_samples
        self.texts = [
            "I'm feeling stressed and overworked.",
            "All good, just a regular day.",
            "I can't focus lately and my sleep is poor.",
            "I've been glued to my screen for hours.",
            "I feel anxious when I'm not working.",
            "My smartwatch says my heart rate is up.",
            "I took a break and feel better.",
            "I keep checking emails late at night."
        ]
        self.labels = np.random.randint(0, len(RISK_CATEGORIES), size=num_samples)
    def __len__(self):
        return self.num_samples
    def __getitem__(self, idx):
        # Randomly select a text
        text = [np.random.choice(self.texts)]
        # Simulate temporal data: [seq_len, features]
        temporal = torch.randn(168, 24)
        # Simulate biometric data: [channels, time_steps]
        biometric = torch.randn(4, 256)
        label = self.labels[idx]
        return {
            'text': text,
            'temporal': temporal,
            'biometric': biometric,
            'label': label
        }

def collate_fn(batch):
    texts = [item['text'][0] for item in batch]
    temporal = torch.stack([item['temporal'] for item in batch])
    biometric = torch.stack([item['biometric'] for item in batch])
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    return {
        'text': texts,
        'temporal': temporal,
        'biometric': biometric,
        'label': labels
    }

# ------------------ Training and Evaluation ------------------

def train_one_epoch(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0
    for batch in dataloader:
        inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in batch.items() if k != 'label'}
        labels = batch['label'].to(DEVICE)
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
    return total_loss / len(dataloader.dataset)

def evaluate(model, dataloader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in batch.items() if k != 'label'}
            labels = batch['label'].to(DEVICE)
            logits = model(inputs)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return acc, prec, rec, f1

# ------------------ Main Script ------------------

if __name__ == "__main__":
    # 1. Prepare synthetic data
    train_dataset = SyntheticMhGPTDataset(num_samples=80)
    test_dataset = SyntheticMhGPTDataset(num_samples=20)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    # 2. Initialize model, optimizer, loss
    model = AdaptedMhGPT().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    # 3. Training loop
    NUM_EPOCHS = 3
    for epoch in range(NUM_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        acc, prec, rec, f1 = evaluate(model, test_loader)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} | Test Acc: {acc:.3f} | Prec: {prec:.3f} | Rec: {rec:.3f} | F1: {f1:.3f}")

    # 4. Example prediction
    model.eval()
    for batch in test_loader:
        inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in batch.items() if k != 'label'}
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        for i, pred in enumerate(preds):
            print(f"Sample {i}: {RISK_CATEGORIES[pred]}")
        break  # Only show first batch
