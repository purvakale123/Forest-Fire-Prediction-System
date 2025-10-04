from flask import Flask, request, render_template
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ---- Train model once at startup ----
df = pd.read_csv("forest_fire.csv")
X = df.iloc[:, 1:-1].values
y = df.iloc[:, -1].values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

model = LogisticRegression()
model.fit(X_train, y_train)


def get_measures(prob):
    """
    Suggest preventive measures based on the predicted probability.
    """
    if prob >= 0.8:
        return [
            "Deploy fire-watch patrols immediately.",
            "Inform local forest authorities and nearby residents.",
            "Clear dry leaves/combustible materials around sensitive areas.",
            "Keep firefighting equipment ready."
        ]
    elif prob >= 0.5:
        return [
            "Increase monitoring frequency and set up lookout towers.",
            "Prepare water sources and firebreaks.",
            "Educate villagers about emergency contact numbers."
        ]
    else:
        return [
            "Maintain regular clearing of dry vegetation.",
            "Continue routine monitoring and weather checks.",
            "Ensure emergency contacts remain updated."
        ]


@app.route("/")
def home():
    return render_template("forest_fire.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = [float(x) for x in request.form.values()]
    except ValueError:
        return render_template("forest_fire.html",
                               pred="Please enter valid numeric values.")

    arr = np.array([values])
    prob = model.predict_proba(arr)[0][1]

    if prob >= 0.5:
        result = f"🔥 Your Forest is in Danger. Probability: {prob:.2f}"
        advice = "Take preventive measures!"
    else:
        result = f"✅ Your Forest is Safe. Probability: {prob:.2f}"
        advice = "No immediate action required."

    measures = get_measures(prob)

    return render_template("forest_fire.html",
                           pred=result,
                           bhai=advice,
                           measures=measures)


if __name__ == "__main__":
    app.run(debug=True)
