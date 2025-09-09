from tensorflow import keras
import gradio as gr
import numpy as np

# ✅ Charger le modèle
model = keras.models.load_model("mon_modele_auto_mpg.h5")

# Fonction prédiction
def predict_mpg(cylinders, horsepower, weight, acceleration, model_year, origin):
    input_data = np.array([[cylinders, horsepower, weight, acceleration, model_year, origin]])
    prediction = model.predict(input_data)
    return f"🔧 Predicted MPG: {prediction[0][0]:.2f}"

# Interface Gradio
iface = gr.Interface(
    fn=predict_mpg,
    inputs=[
        gr.Number(label="Cylinders"),
        gr.Number(label="Horsepower"),
        gr.Number(label="Weight"),
        gr.Number(label="Acceleration"),
        gr.Number(label="Model Year"),
        gr.Number(label="Origin (1=USA, 2=Europe, 3=Japan)")
    ],
    outputs=gr.Text(label="Predicted MPG"),
    title="Auto MPG Prediction",
    description="Enter car specs to predict miles per gallon (MPG) using a trained deep learning model."
)

iface.launch()
