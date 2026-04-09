import pandas as pd
import numpy as np
import torch

MODEL_PATH = "models/lstm_model.pth"
SEQUENCE_LENGTH = 7   # number of past days
FORECAST_DAYS = 7     # predict next 7 days

def predict_risk(model):
    df = pd.read_csv("data/time_series.csv")

    # Keep only numeric columns
    df_numeric = df.select_dtypes(include=[np.number])
    df_numeric = df[["temperature", "humidity", "rainfall", "disease_cases"]]  # adjust to YOUR columns

    # Get last N days
    sequence = df_numeric.tail(SEQUENCE_LENGTH).values

    # Convert to tensor → shape: (1, seq_len, features)
    input_tensor = torch.tensor(sequence).float().unsqueeze(0)

    model.eval()
    predictions = []

    current_input = input_tensor

    with torch.no_grad():
        for _ in range(FORECAST_DAYS):
            output = model(current_input)

            # Get predicted risk
            pred = output.item()
            predictions.append(pred)

            # Append prediction to sequence (rolling window)
            next_step = current_input[:, -1, :].clone()
            next_step[:, 0] = pred  # assuming first feature is risk

            next_step = next_step.unsqueeze(1)

            current_input = torch.cat((current_input[:, 1:, :], next_step), dim=1)

    return predictions