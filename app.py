from flask import Flask, render_template, request
import joblib
import requests
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load('model/agri_model.pkl')

# Your OpenWeatherMap API Key (Register for free at openweathermap.org)
API_KEY = "YOUR_API_KEY_HERE"

def get_weather_data(city):
    """Fetches real-time temperature, humidity, and rainfall from OpenWeatherMap."""
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        temp = data['main']['temp']
        humidity = data['main']['humidity']
        # Rainfall is tricky; the API might not always return it if it's not raining.
        # We default to a standard value or ask user input if preferred.
        rainfall = data.get('rain', {}).get('1h', 100) # Defaulting to 100mm if no rain data
        return temp, humidity, rainfall
    return None, None, None

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    if request.method == 'POST':
        try:
            # Get User Inputs (Soil Data)
            N = float(request.form['nitrogen'])
            P = float(request.form['phosphorus'])
            K = float(request.form['potassium'])
            ph = float(request.form['ph'])
            city = request.form['city']

            # Get Automated Inputs (Weather Data)
            temp, humidity, rain = get_weather_data(city)

            if temp is not None:
                # Make Prediction
                input_data = np.array([[N, P, K, temp, humidity, ph, rain]])
                prediction = model.predict(input_data)[0]
            else:
                prediction = "Error fetching weather data. Please check city name."

        except Exception as e:
            prediction = f"Error: {e}"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)