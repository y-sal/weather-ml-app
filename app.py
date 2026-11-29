"""Weather ML Flask application based on the instructor's incomplete starter.

The model is trusted course material; never unpickle an unknown user's model.
"""
from pathlib import Path
from functools import lru_cache
import time
import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import pickle

app = Flask(__name__)
MODEL_PATH = Path(__file__).resolve().parent / 'model' / 'model.pkl'
WEATHER_CLASSES = ['clear', 'cloudy', 'drizzly', 'foggy', 'hazey', 'misty', 'rainy', 'smokey', 'thunderstorm']
REQUIRED = ('temperature', 'pressure', 'humidity', 'wind_speed', 'wind_deg')
OPTIONAL = ('rain_1h', 'rain_3h', 'snow', 'clouds')
MODEL_COLUMNS = ['temp', 'pressure', 'humidity', 'wind_speed', 'wind_deg', 'rain_1h', 'rain_3h', 'snow_3h', 'clouds_all']

@lru_cache(maxsize=1)
def load_model(model_path=None):
    """Load the trained course model once per process."""
    with open(model_path or MODEL_PATH, 'rb') as handle:
        return pickle.load(handle)

def classify_weather(features):
    """Map an actual numeric model prediction to one of nine weather labels."""
    numeric = np.asarray(features, dtype=float).reshape(1, 9)
    if not np.isfinite(numeric).all():
        raise ValueError('All nine input measurements must be finite numbers.')
    model = load_model()
    names = list(getattr(model, 'feature_names_in_', MODEL_COLUMNS))
    input_frame = pd.DataFrame(numeric, columns=names)
    start = time.perf_counter()
    prediction_index = int(model.predict(input_frame)[0])
    latency = round((time.perf_counter() - start) * 1000, 2)
    if not 0 <= prediction_index < len(WEATHER_CLASSES):
        raise ValueError('Model prediction was outside the supported weather classes.')
    return WEATHER_CLASSES[prediction_index], latency

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'GET':
        return render_template('form.html')
    try:
        values = [float(request.form[field]) for field in REQUIRED]
        values.extend(float(request.form.get(field, '') or 0) for field in OPTIONAL)
        prediction, latency = classify_weather(values)
    except (KeyError, ValueError, TypeError) as exc:
        return render_template('form.html', error=f'Error processing input: {exc}'), 400
    return render_template('result.html', prediction=prediction, latency=latency)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
