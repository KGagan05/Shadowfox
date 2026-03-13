from flask import Flask, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("models/car_price_model.pkl", "rb"))


@app.route("/")
def home():
    return "Car Price Prediction API Running"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    features = [
        data["Present_Price"],
        data["Kms_Driven"],
        data["Owner"],
        data["Car_Age"],
        data["Fuel_Type_Diesel"],
        data["Fuel_Type_Petrol"],
        data["Seller_Type_Individual"],
        data["Transmission_Manual"]
    ]

    features = np.array(features).reshape(1,-1)

    prediction = model.predict(features)

    return jsonify({
        "Predicted Price": float(prediction[0])
    })



if __name__ == "__main__":
    app.run(debug=True)