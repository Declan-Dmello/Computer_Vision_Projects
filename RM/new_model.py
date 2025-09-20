import numpy as np
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Define the WorkPatternModel
class WorkPatternModel(nn.Module):
    def __init__(self, input_dim):
        super(WorkPatternModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

# Training functions
def train_work_model(model, data, labels, epochs=5):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    dataset = TensorDataset(torch.tensor(data, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32).unsqueeze(1))
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    model.train()
    for epoch in range(epochs):
        for batch in loader:
            inputs, targets = batch
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

def train_comm_model(model, texts, labels, epochs=1):
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    criterion = nn.CrossEntropyLoss()
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
    labels = torch.tensor(labels, dtype=torch.long)  # <-- Fix: ensure labels are of type Long
    dataset = TensorDataset(inputs['input_ids'], inputs['attention_mask'], labels)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    model.train()
    for epoch in range(epochs):
        for batch in loader:
            input_ids, attention_mask, targets = batch
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, targets)
            loss.backward()
            optimizer.step()

# Generate synthetic data
np.random.seed(42)
torch.manual_seed(42)
num_employees = 500
labels = np.random.randint(0, 2, num_employees)
work_patterns = []
for label in labels:
    if label == 1:
        session_duration = np.random.uniform(5, 10)
        num_logins = np.random.uniform(7, 10)
    else:
        session_duration = np.random.uniform(0, 5)
        num_logins = np.random.uniform(1, 7)
    avg_login_time = np.random.uniform(0, 24)
    work_patterns.append([avg_login_time, session_duration, num_logins])
work_patterns = np.array(work_patterns)
positive_texts = ["I'm feeling overwhelmed with work.", "I can't stop checking my email.", "I think I'm addicted to social media."]
negative_texts = ["Work is going well.", "I'm managing my time effectively.", "I feel balanced."]
texts = [np.random.choice(positive_texts) if label == 1 else np.random.choice(negative_texts) for label in labels]

# Split into train and test
train_size = 400
test_size = 100
train_work_patterns = work_patterns[:train_size]
train_texts = texts[:train_size]
train_labels = labels[:train_size]
test_work_patterns = work_patterns[train_size:]
test_texts = texts[train_size:]
test_labels = labels[train_size:]

# Split train into clients
num_clients = 5
client_size = train_size // num_clients
client_data = []
for i in range(num_clients):
    start = i * client_size
    end = (i + 1) * client_size
    client_work_patterns = train_work_patterns[start:end]
    client_texts = train_texts[start:end]
    client_labels = train_labels[start:end]
    client_data.append((client_work_patterns, client_texts, client_labels))

# Initialize global models
global_work_model = WorkPatternModel(input_dim=3)
global_comm_model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

# Train client models
client_work_models = []
for client in client_data:
    work_data, _, labels = client
    work_model = WorkPatternModel(input_dim=3)
    work_model.load_state_dict(global_work_model.state_dict())
    train_work_model(work_model, work_data, labels)
    client_work_models.append(work_model)

client_comm_models = []
for client in client_data:
    _, texts, labels = client
    comm_model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
    comm_model.load_state_dict(global_comm_model.state_dict())
    train_comm_model(comm_model, texts, labels)
    client_comm_models.append(comm_model)

# Aggregate models
global_work_state = global_work_model.state_dict()
for key in global_work_state:
    global_work_state[key] = torch.mean(torch.stack([m.state_dict()[key] for m in client_work_models]), dim=0)
global_work_model.load_state_dict(global_work_state)

global_comm_state = global_comm_model.state_dict()
for key in global_comm_state:
    global_comm_state[key] = torch.mean(torch.stack([m.state_dict()[key] for m in client_comm_models]), dim=0)
global_comm_model.load_state_dict(global_comm_state)

# Add noise for differential privacy
for key in global_work_state:
    noise = torch.normal(0, 0.01, size=global_work_state[key].shape)
    global_work_state[key] += noise
global_work_model.load_state_dict(global_work_state)

for key in global_comm_state:
    noise = torch.normal(0, 0.01, size=global_comm_state[key].shape)
    global_comm_state[key] += noise
global_comm_model.load_state_dict(global_comm_state)

# Predict on test data

global_work_model.eval()
with torch.no_grad():
    test_work_inputs = torch.tensor(test_work_patterns, dtype=torch.float32)
    work_preds = global_work_model(test_work_inputs).squeeze().numpy()

test_inputs = tokenizer(test_texts, padding=True, truncation=True, return_tensors='pt')
global_comm_model.eval()
with torch.no_grad():
    outputs = global_comm_model(**test_inputs)
    comm_preds = torch.softmax(outputs.logits, dim=1)[:,1].numpy()

final_preds = (work_preds + comm_preds) / 2
binary_preds = (final_preds > 0.5).astype(int)
accuracy = np.mean(binary_preds == test_labels)
print(f"Test Accuracy: {accuracy:.4f}")