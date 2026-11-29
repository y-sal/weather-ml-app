import unittest
from app import app

class TestAppSmoke(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_prediction_route_success(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)

    def test_get_form(self):
        response = self.client.get('/')
        self.assertIn(b'Weather Classification', response.data)
        self.assertIn(b'name="temperature"', response.data)

if __name__ == '__main__':
    unittest.main()
