import gradio as gr
import sklearn
import requests
import cloudpickle as cp
import gradio as gr
import pandas as pd


# Setting up the feature names
feature_names = [
    'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)',
    'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)',
    'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR',
    'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
]

# Load the trained model from the local file
with open("rf_model_parkinson", "rb") as f:
    rf = cp.load(f)


def detect_Parkinson(variables):
    lines = [line.strip() for line in variables.strip().split("\n") if line.strip()]

    if len(lines) != len(feature_names):
        return f"⚠️ Expected {len(feature_names)} values, got {len(lines)}. Please enter one number per line."

    try:
        values = [float(v) for v in lines]
    except ValueError as e:
        return f"⚠️ Could not parse input as numbers: {e}"

    df_temp = pd.DataFrame([values], columns=feature_names)
    prediction = rf.predict(df_temp)

    if prediction[0] == 1:
        return "Predicted label: 1 ––> 🔴 Parkinson Detected"
    else:
        return "Predicted label: 0 ––> 🟢 Parkinson Not Detected"

inputs = [gr.Textbox(lines=22, value="\n".join(feature_names))]
outputs = [gr.Textbox()]
demo = gr.Interface(detect_Parkinson, inputs, outputs)
demo.launch(server_name="0.0.0.0", server_port=7860)