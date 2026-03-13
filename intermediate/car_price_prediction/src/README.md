📌 Project Overview

This project focuses on building a Machine Learning model to predict the selling price of used cars based on several important features such as fuel type, kilometers driven, showroom price, car age, number of owners, seller type, and transmission type.

The system allows users to input car details and receive an estimated selling price using a trained Random Forest Regression model. The project also includes data preprocessing, exploratory data analysis (EDA), model training, evaluation, and deployment using a Flask API.

This project was developed as part of the ShadowFox Machine Learning Internship (Intermediate Level).

⸻

🎯 Problem Statement

Develop a machine learning model that predicts the approximate selling price of a used car based on various attributes of the vehicle.

Input Features
	•	Present Price (Showroom price of the car)
	•	Kilometers Driven
	•	Number of Previous Owners
	•	Car Age (Years of service)
	•	Fuel Type (Petrol / Diesel)
	•	Seller Type (Dealer / Individual)
	•	Transmission Type (Manual / Automatic)

Output
	•	Predicted selling price of the car.

⸻

📂 Project Structure
car_price_prediction
│
├── configs
│
├── data
│   └── raw
│       └── car.csv
│
├── models
│   └── car_price_model.pkl
│
├── notebooks
│   └── EDA.ipynb
│
├── results
│   └── predictions.csv
│
├── src
│   ├── preprocessing.py
│   ├── train_model.py
│   └── predict.py
│
├── test
│   └── car_price_prediction.py
│
├── requirements.txt
└── README.md

⚙️ Machine Learning Pipeline

The project follows a structured ML pipeline workflow:

1️⃣ Data Collection

The dataset contains information about used cars including their price, usage details, and specifications.

2️⃣ Exploratory Data Analysis (EDA)

Performed using Pandas, Matplotlib, and Seaborn to:
	•	Understand feature distributions
	•	Identify correlations
	•	Detect potential outliers
	•	Analyze relationships between features and selling price

3️⃣ Data Preprocessing

Data preprocessing includes:
	•	Creating Car Age from the manufacturing year
	•	Removing unnecessary columns
	•	Encoding categorical variables using One-Hot Encoding
	•	Feature selection

4️⃣ Model Training

The model was trained using:

Random Forest Regressor

Reason for choosing this model:
	•	Handles non-linear relationships well
	•	Robust to overfitting
	•	Works well with tabular data

5️⃣ Model Evaluation

The model performance is evaluated using:
	•	R² Score
	•	Mean Squared Error
	•	Prediction vs Actual comparison

Achieved performance:

R² Score ≈ 0.96

This indicates the model explains 96% of the variance in the car price dataset.

6️⃣ Model Saving

The trained model is serialized using Pickle and stored in:
models/car_price_model.pkl

🌐 API Deployment

A Flask API was implemented to serve the trained model for predictions.

Endpoint
POST /predict

Example Request
{
"Present_Price":5.59,
"Kms_Driven":27000,
"Owner":0,
"Car_Age":5,
"Fuel_Type_Diesel":0,
"Fuel_Type_Petrol":1,
"Seller_Type_Individual":1,
"Transmission_Manual":1
}

Example Response
{
"Predicted Price": 3.87
}

🧪 How to Run the Project

1️⃣ Clone the Repository
2️⃣ Create Virtual Environment
python -m venv .venv
source .venv/bin/activate
3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Train the Model
python src/train_model.py
5️⃣ Run the API
python test/car_price_prediction.py
6️⃣ Test the API
curl -X POST http://localhost:5000/predict \
-H "Content-Type: application/json" \
-d '{
"Present_Price":5.59,
"Kms_Driven":27000,
"Owner":0,
"Car_Age":5,
"Fuel_Type_Diesel":0,
"Fuel_Type_Petrol":1,
"Seller_Type_Individual":1,
"Transmission_Manual":1
}'



