import unittest
from fastapi.testclient import TestClient
from api import app, sample, flags, lock


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_readiness(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ready")

    def test_contract(self):
        result = self.client.post("/predict", json=sample)
        self.assertEqual(result.status_code, 200)
        self.assertIn("demand_gw", result.json())
        self.assertIsInstance(result.json()["warning"], bool)
        self.assertEqual(result.json(), self.client.post("/predict", json=sample).json())

    def test_rejection_counted(self):
        before = self.client.get("/metrics").json()["requests"]
        for bad in [{}, dict(sample, unexpected=True)]:
            self.assertEqual(self.client.post("/predict", json=bad).status_code, 422)
        after = self.client.get("/metrics").json()
        self.assertEqual(after["requests"], before+2)
        self.assertGreaterEqual(after["status_codes"]["422"], 2)

    def test_alert_boundary(self):
        with lock:
            flags.clear()
            flags.extend([True]*4 + [False]*15)
        self.assertFalse(self.client.get("/metrics").json()["alert"])
        with lock:
            flags.append(False)
        self.assertTrue(self.client.get("/metrics").json()["alert"])

    def test_model_output(self):
        data = self.client.post("/predict", json=sample).json()
        self.assertTrue(0 < data["demand_gw"] < 20)
