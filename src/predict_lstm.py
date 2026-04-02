import torch
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from lstm_model import LSTMModel

def predict_risk():
    data = pd.read_csv("data/time_series.csv")

    features = data[['temperature', 'humidity', 'rainfall', 'disease_cases']].values

    scaler = MinMaxScaler()
    features = scaler.fit_transform(features)

    # Take last 5 days
    sequence = features[-5:]
    sequence = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0)

    model = LSTMModel()
    model.load_state_dict(torch.load("lstm_model.pth", map_location='cpu'))
    model.eval()

    with torch.no_grad():
        prediction = model(sequence).item()

    if prediction < 0.3:
        return "Low Risk"
    elif prediction < 0.6:
        return "Medium Risk"
    else:
        return "High Risk"

if __name__ == "__main__":
    print("Predicted Risk:", predict_risk())