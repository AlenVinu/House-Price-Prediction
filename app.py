from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load trained pipeline model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load dataset once on startup
try:
    df_dataset = pd.read_csv("dataset.csv")
    df_dataset.columns = df_dataset.columns.str.strip()
    df_dataset['Location'] = df_dataset['Location'].str.strip()
    unique_locations = sorted(df_dataset['Location'].dropna().unique().tolist())
except Exception:
    df_dataset = pd.DataFrame()
    unique_locations = []


def get_dashboard_stats():
    """Compute dashboard statistics from the dataset."""
    if df_dataset.empty:
        return {}

    df = df_dataset.copy()
    df['Price_Lakhs'] = df['Price'] / 100000

    # Overall stats
    total_listings = len(df)
    avg_price = round(df['Price_Lakhs'].mean(), 2)
    min_price = round(df['Price_Lakhs'].min(), 2)
    max_price = round(df['Price_Lakhs'].max(), 2)

    # Top 6 most popular locations by listing count, with average price
    top_locs = (
        df.groupby('Location')
        .agg(avg_price_lakhs=('Price_Lakhs', 'mean'), count=('Price', 'count'))
        .sort_values('count', ascending=False)
        .head(6)
        .reset_index()
    )
    top_locs['avg_price_lakhs'] = top_locs['avg_price_lakhs'].round(2)

    location_cards = top_locs.to_dict(orient='records')

    # Bedroom distribution - pre-compute percentages for the bar chart
    bedroom_dist_raw = (
        df['No. of Bedrooms']
        .value_counts()
        .sort_index()
        .head(5)
        .to_dict()
    )
    max_count = max(bedroom_dist_raw.values(), default=1)
    bedroom_dist = [
        {
            'bhk': bhk,
            'count': count,
            'pct': round(count / max_count * 100, 1)
        }
        for bhk, count in bedroom_dist_raw.items()
    ]

    # Price ranges (buckets in lakhs)
    bins = [0, 50, 100, 150, 200, 999999]
    labels = ['< 50L', '50–100L', '100–150L', '150–200L', '200L+']
    df['price_range'] = pd.cut(df['Price_Lakhs'], bins=bins, labels=labels)
    price_range_dist = df['price_range'].value_counts().sort_index().to_dict()

    return {
        'total_listings': total_listings,
        'avg_price': avg_price,
        'min_price': min_price,
        'max_price': max_price,
        'location_cards': location_cards,
        'bedroom_dist': bedroom_dist,
        'price_range_dist': {str(k): v for k, v in price_range_dist.items()},
    }


@app.route("/")
def dashboard():
    stats = get_dashboard_stats()
    return render_template("dashboard.html", stats=stats)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    form_data = {
        "area": "", "bedrooms": "", "car_parking": "",
        "security": "", "resale": "", "lift": "",
        "location": "", "furnishing": ""
    }

    if request.method == "POST":
        try:
            form_data["area"] = request.form["area"]
            form_data["bedrooms"] = request.form["bedrooms"]
            form_data["car_parking"] = request.form["car_parking"]
            form_data["security"] = request.form["security"]
            form_data["resale"] = request.form["resale"]
            form_data["lift"] = request.form["lift"]
            form_data["location"] = request.form["location"]
            form_data["furnishing"] = request.form["furnishing"]

            area = float(form_data["area"])
            bedrooms = int(form_data["bedrooms"])

            if bedrooms > 20:
                raise ValueError("Number of bedrooms exceeds realistic limits (max 20).")
            if area > 100000:
                raise ValueError("Area exceeds realistic limits.")
            if area < 100:
                raise ValueError("Area is too small to be realistic (minimum 100 sq ft).")
            if area / max(bedrooms, 1) < 50:
                raise ValueError("The ratio of area to bedrooms is unrealistic. Please check your inputs.")

            binary_fields = {
                "Car Parking": form_data["car_parking"],
                "Security": form_data["security"],
                "Resale": form_data["resale"],
                "Lift": form_data["lift"]
            }
            for field_name, val in binary_fields.items():
                if val not in ["0", "1"]:
                    raise ValueError(f"{field_name} must be exactly '0' or '1'.")

            car_parking = int(form_data["car_parking"])
            security = int(form_data["security"])
            resale = int(form_data["resale"])
            lift = int(form_data["lift"])
            location = form_data["location"]
            furnishing = form_data["furnishing"]
            furnished_status = 1 if furnishing == "Furnished" else 0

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

            prediction_lakhs = model.predict(input_data)[0]
            prediction = round(prediction_lakhs * 100000, 2)

        except Exception as e:
            prediction = str(e)

    return render_template("predict.html", prediction=prediction,
                           form_data=form_data, locations=unique_locations)


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)