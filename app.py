
import numpy as np
import pickle
from flask import Flask, jsonify, request
from flask_cors import CORS

# Initialize Flask
app = Flask(__name__)
CORS(app)

# Load ML model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

print("Loan Prediction Model Loaded Successfully!")


# Home route - API testing
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Loan Prediction API is running"
    })


# Loan prediction route
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        # Prepare input features
        p = []

        # Categorical features
        p.append(1 if data["Gender"].casefold() == "male" else 0)

        p.append(0 if data["Married"].casefold() == "yes" else 1)

        dependents = str(data["Dependents"])
        p.append(3 if dependents == "3+" else int(dependents))

        p.append(0 if data["Education"].casefold() == "graduate" else 1)

        p.append(0 if data["Self_Employed"].casefold() == "yes" else 1)

        # Numerical features
        num_features = [[
            float(data["ApplicantIncome"]),
            float(data["CoapplicantIncome"]),
            float(data["LoanAmount"])
        ]]

        scaled_features = scaler.transform(num_features)

        p.extend(scaled_features[0].tolist())

        # Credit history
        p.append(int(data["Credit_History"]))

        # Property area
        area = data["Property_Area"].casefold()

        if area == "rural":
            p.append(2)

        elif area == "semiurban":
            p.append(0)

        elif area == "urban":
            p.append(1)

        else:
            return jsonify({
                "status": "error",
                "message": "Invalid Property Area"
            }), 400

        # ML prediction
        arr = np.array([p])
        prediction = model.predict(arr)

        result = (
            "HURRAY!!! ELIGIBLE FOR LOAN"
            if prediction[0] == 0
            else "OOPS!!! NOT ELIGIBLE FOR LOAN"
        )

        return jsonify({
            "status": "success",
            "prediction": int(prediction[0]),
            "result": result
        })

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


# Local testing
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
