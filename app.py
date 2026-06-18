from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained models
yield_model = joblib.load("yield_model.pkl")
crop_model = joblib.load("crop_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Retrieve form data
        data = request.form
        soil_pH = float(data["soil_pH"])
        nitrogen = float(data["nitrogen"])
        phosphorus = float(data["phosphorus"])
        rainfall = float(data["rainfall"])
        temperature = float(data["temperature"])

        # Prepare input data for prediction
        input_data = pd.DataFrame([[soil_pH, nitrogen, phosphorus, rainfall, temperature]],
                                  columns=['Soil pH', 'Nitrogen', 'Phosphorus', 'Rainfall (mm)', 'Temperature (°C)'])

        # Make predictions
        predicted_yield = yield_model.predict(input_data)[0]
        predicted_crop = crop_model.predict(input_data)[0]

        # Return predictions as JSON
        return jsonify({"Predicted Crop": predicted_crop, "Predicted Yield (kg/ha)": predicted_yield})
    
    except Exception as e:
        # Handle errors gracefully
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)
