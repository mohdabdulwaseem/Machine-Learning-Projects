
import pickle
import pandas as pd

from flask import Flask, render_template, request

app = Flask(__name__)

# Load ML model directly
with open("MLR_MODEL1.pkl", "rb") as file:
    model = pickle.load(file)

print("Model loaded successfully!")
print("Expected features:", model.n_features_in_)

# Independent variables
FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition"
]

# Check feature count
if model.n_features_in_ != 8:
    raise ValueError("Your model must contain 8 features.")


# Home page
@app.route("/")
def home():
    return render_template(
        "index.html",
        prediction_text=None,
        error_text=None
    )


# Prediction page
@app.route("/predict", methods=["POST"])
def prediction():

    try:
        # Get input values
        bedrooms = float(request.form["bedrooms"])
        bathrooms = float(request.form["bathrooms"])
        sqft_living = float(request.form["sqft_living"])
        sqft_lot = float(request.form["sqft_lot"])
        floors = float(request.form["floors"])
        waterfront = float(request.form["waterfront"])
        view = float(request.form["view"])
        condition = float(request.form["condition"])

        # Create DataFrame
        input_data = pd.DataFrame([[
            bedrooms,
            bathrooms,
            sqft_living,
            sqft_lot,
            floors,
            waterfront,
            view,
            condition
        ]], columns=FEATURES)

        # Match model training column order
        if hasattr(model, "feature_names_in_"):
            input_data = input_data[
                list(model.feature_names_in_)
            ]

        # Predict house price
        predicted_price = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction_text=f"{predicted_price:,.2f}",
            error_text=None
        )

    except (ValueError, KeyError) as error:
        return render_template(
            "index.html",
            prediction_text=None,
            error_text=str(error)
        )


# Run application
if __name__ == "__main__":
    app.run(debug=True)
