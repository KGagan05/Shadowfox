import pickle
import numpy as np

model = pickle.load(open("models/car_price_model.pkl", "rb"))


def predict_price(features):

    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)

    return prediction[0]