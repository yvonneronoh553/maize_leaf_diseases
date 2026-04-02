import torch
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from lstm_model import LSTMModel

# Load data
data = pd.read_csv("data/time_series.csv")

features = data[['temperature', 'humidity', 'rainfall', 'disease_cases']].values

scaler = MinMaxScaler()
features = scaler.fit_transform(features)

# Create sequences
def create_sequences(data, seq_length=5):
    sequences = []
    labels = []

    for i in range(len(data) - seq_length):
        sequences.append(data[i:i+seq_length])
        labels.append(data[i+seq_length][-1])  # disease_cases

    return torch.tensor(sequences, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)

X, y = create_sequences(features)

model = LSTMModel()
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(20):
    outputs = model(X)
    loss = criterion(outputs.squeeze(), y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Save model
torch.save(model.state_dict(), "lstm_model.pth")
print("LSTM model saved!")