import unittest
from app import app

class TestModelAppIntegration(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_model_app_integration(self):
        data = dict(temperature='275.15', pressure='1013', humidity='85', wind_speed='3.6',
                    wind_deg='180', rain_1h='0', rain_3h='0', snow='0', clouds='20')
        response = self.client.post('/', data=data)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'The weather is:', response.data)
        self.assertIn(b'Prediction time:', response.data)
        html = response.data.decode('utf-8').lower()
        valid = ('clear', 'cloudy', 'drizzly', 'foggy', 'hazey', 'misty', 'rainy', 'smokey', 'thunderstorm')
        self.assertTrue(any(f'the weather is:</strong> {label}' in html for label in valid),
                        msg='The result page did not display a supported weather class.')

if __name__ == '__main__':
    unittest.main()
