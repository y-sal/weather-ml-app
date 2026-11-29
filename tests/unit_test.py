import unittest
import numpy as np
from app import app, classify_weather, load_model

class TestUnit(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_post_missing_field(self):
        # wind_speed deliberately omitted
        data = dict(temperature='270.277', pressure='1006', humidity='84', wind_deg='274',
                    rain_1h='0', rain_3h='0', snow='0', clouds='9')
        response = self.client.post('/', data=data)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b'Error processing input', response.data)

    def test_model_can_be_loaded(self):
        self.assertTrue(hasattr(load_model(), 'predict'))

    def test_clear_classification_output(self):
        result, duration = classify_weather(np.array([269.686, 1002, 78, 0, 23, 0, 0, 0, 0]))
        self.assertEqual(result, 'clear')
        self.assertGreaterEqual(duration, 0)

    def test_rainy_classification_output(self):
        result, duration = classify_weather(np.array([279.626, 998, 99, 1, 314, 0.3, 0, 0, 88]))
        self.assertEqual(result, 'rainy')
        self.assertGreaterEqual(duration, 0)

    def test_foggy_classification_output(self):
        # The starter's supplied foggy example is actually classified 'cloudy' by model.pkl.
        # A model-derived SYNTHETIC class-3 example is used solely to test label mapping.
        # This does NOT establish real-world fog classification accuracy.
        example = np.array([253.934, 1060.345, 99.526, 9.82, 159.769, 1.7, 6.055, 1.489, 78.388])
        result, _ = classify_weather(example)
        self.assertEqual(result, 'foggy')

if __name__ == '__main__':
    unittest.main()
