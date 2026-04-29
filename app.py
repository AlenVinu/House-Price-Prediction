from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained pipeline model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    form_data = {
        "area": "",
        "bedrooms": "",
        "car_parking": "",
        "security": "",
        "resale": "",
        "lift": "",
        "location": "",
        "furnishing": ""
    }

    if request.method == "POST":
        try:
            # Store input values
            form_data["area"] = request.form["area"]
            form_data["bedrooms"] = request.form["bedrooms"]
            form_data["car_parking"] = request.form["car_parking"]
            form_data["security"] = request.form["security"]
            form_data["resale"] = request.form["resale"]
            form_data["lift"] = request.form["lift"]
            form_data["location"] = request.form["location"]
            form_data["furnishing"] = request.form["furnishing"]

            # Convert input values
            area = float(form_data["area"])
            bedrooms = int(form_data["bedrooms"])
            car_parking = int(form_data["car_parking"])
            security = int(form_data["security"])
            resale = int(form_data["resale"])
            lift = int(form_data["lift"])
            location = form_data["location"]

            # FurnishedStatus from UI
            furnishing = form_data["furnishing"]
            furnished_status = 1 if furnishing == "Furnished" else 0

            # Create dataframe in the same format used by model.py
            input_data = pd.DataFrame([{
                "Area": area,
                "Location": location,
                "No. of Bedrooms": bedrooms,
                "CarParking": car_parking,
                "24X7Security": security,
                "Resale": resale,
                "LiftAvailable": lift,
                "FurnishedStatus": furnished_status
            }])

            # Predict (output is in lakhs)
            prediction_lakhs = model.predict(input_data)[0]

            # Convert lakhs to rupees
            prediction = round(prediction_lakhs * 100000, 2)

        except Exception as e:
            prediction = str(e)

    return render_template("index.html", prediction=prediction, form_data=form_data)

if __name__ == "__main__":
    app.run(debug=True)