import os
import joblib
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

# Flask application initialization
web_application = Flask(__name__)

# Configuration constants - paths to saved artifacts
NEURAL_NET_FILE = "model.h5"
NORMALIZATION_FILE = "scaler.save"

# Loading pre-trained neural network
trained_model = load_model(NEURAL_NET_FILE)

# Attempting to load feature normalizer if it exists
feature_normalizer = None
if os.path.exists(NORMALIZATION_FILE):
    feature_normalizer = joblib.load(NORMALIZATION_FILE)

@web_application.route("/")
def index_page():
    # Displays the HTML template containing the input form
    return render_template("index.html")

@web_application.route("/predict", methods=["POST"])
def calculate_prediction():
    # Processes form submission and returns property value estimation
    try:
        # Extracting property characteristics from submitted form
        square_footage = float(request.form["area"])
        num_bedrooms = int(request.form["bedrooms"])
        num_bathrooms = int(request.form["bathrooms"])
        floor_count = int(request.form["stories"])
        parking_spaces = int(request.form["parking"])

        # Constructing feature array for prediction
        property_features = np.array([[square_footage, num_bedrooms, num_bathrooms, floor_count, parking_spaces]])

        # Applying normalization if normalizer was loaded successfully
        if feature_normalizer is not None:
            property_features = feature_normalizer.transform(property_features)

        # Running prediction through neural network
        estimated_value = trained_model.predict(property_features)[0][0]

        # Creating formatted output string
        output_message = f"Estimated House Price: ${estimated_value:,.2f}"
    except Exception as error:
        output_message = f"Error: {str(error)}"

    return render_template("index.html", result=output_message)

# Application entry point
if __name__ == "__main__":
    # Runs development server with debugging enabled
    web_application.run(debug=True)