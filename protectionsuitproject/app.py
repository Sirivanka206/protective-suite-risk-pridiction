from flask import Flask, render_template, request
import joblib
import numpy as np
app = Flask(__name__)
model = joblib.load("model.pkl")
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        temperature = float(request.form["temperature"])
        humidity = float(request.form["humidity"])
        gas_level = float(request.form["gas_level"])
        pressure = float(request.form["pressure"])

        input_data = np.array([[temperature, humidity, gas_level, pressure]])
        prediction = model.predict(input_data)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
