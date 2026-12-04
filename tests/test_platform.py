import unittest

from fastapi.testclient import TestClient

from app import PAGES, app
from services.catalog import CAMPAIGN, PROJECTS, dataset, project_dir, read_table
from services.inference import choices
from services.replay import SCENARIOS, SOURCES


class PlatformTests(unittest.TestCase):
    client = TestClient(app)

    def get(self, url, **params):
        response = self.client.get(url, params=params)
        self.assertEqual(response.status_code, 200, response.text[:500])
        return response

    def test_navigation_and_datasets(self):
        home = self.get("/")
        self.assertTrue(home.text.startswith("<!DOCTYPE html>"))
        self.assertIn("ENSAM Casablanca", home.text)
        self.assertEqual(self.get("/favicon.ico").headers["content-type"], "image/vnd.microsoft.icon")
        self.assertGreater(len(self.get("/assets/plotly.js").content), 1_000_000)
        catalog = self.get("/api/projects").json()
        self.assertEqual(set(catalog), set(PROJECTS))
        for key in PROJECTS:
            with self.subTest(project=key):
                for page in PAGES:
                    html = self.get(f"/projects/{key}/{page}").text
                    self.assertTrue(html.startswith("<!DOCTYPE html>"))
                    self.assertIn(PROJECTS[key]["title"], html)
                profile = self.get(f"/api/{key}/profile").json()
                self.assertEqual(profile["count"], catalog[key]["count"])
                data = self.get(f"/api/{key}/data", limit=3, order=profile["numeric"][0]).json()
                self.assertEqual(len(data["rows"]), 3)
                self.assertEqual(len(self.get(f"/api/{key}/variable", column=profile["numeric"][0]).json()), profile["count"])
                files = self.get(f"/api/{key}/artifacts").json()
                csv = next(path for path in files if path.endswith(".csv"))
                self.assertIn("attachment", self.get(f"/files/{key}/{csv}", download=True).headers["content-disposition"])
                self.assertTrue(self.get(f"/files/{key}/{csv}", preview=True).json())
                self.assertEqual(self.client.get(f"/files/{key}/config.py").status_code, 404)

    def test_models_match_archived_estimates(self):
        for key in PROJECTS:
            for name in choices(key):
                with self.subTest(project=key, model=name):
                    info = self.get(f"/api/{key}/model", model=name).json()
                    root = project_dir(key)
                    if key == "soft_sensor":
                        row = read_table(root / "resultats/etape6/predictions_residus.csv").iloc[0]
                        index, expected = int(row["Index source"]), row["MLP" if name == "mlp" else "Linéaire"]
                    elif key == "methane":
                        row = read_table(root / "resultats/etape6/predictions.csv").iloc[0]
                        index, expected = int(row["index"]), row[name]
                    else:
                        gas, kind = name.split("/")
                        row = read_table(root / CAMPAIGN / f"predictions_{gas}.csv").iloc[0]
                        timestamps = dataset(key)["Horodatage"].dt.strftime("%Y-%m-%d %H:%M:%S")
                        index, expected = int(timestamps[timestamps.eq(row["date"])].index[0]), row[kind]
                    sample = self.get(f"/api/{key}/sample", model=name, index=index).json()
                    self.assertEqual(set(info["columns"]), set(sample["values"]))
                    response = self.client.post(f"/api/{key}/predict", json={"model": name, "values": sample["values"]})
                    self.assertEqual(response.status_code, 200, response.text[:500])
                    self.assertAlmostEqual(response.json()["estimate"], expected, places=7)
                    bad = self.client.post(f"/api/{key}/predict", json={"model": name, "values": {}})
                    self.assertEqual(bad.status_code, 422)
        self.assertEqual(self.client.post("/api/master_mit/predict", json={"model": "mlp", "values": {}}).status_code, 404)

    def test_comparisons_and_replays(self):
        for key, targets in SOURCES.items():
            self.assertTrue(self.get(f"/api/{key}/comparison").json())
            for target in targets:
                with self.subTest(project=key, target=target):
                    self.assertTrue(self.get(f"/api/{key}/series", target=target).json()["rows"])
                    scenarios = ["historique"] if key == "master_mit" else SCENARIOS
                    for scenario in scenarios:
                        rows = self.get(f"/api/{key}/series", replay=True, target=target, scenario=scenario).json()["rows"]
                        self.assertTrue(rows)
                        self.assertIn("residu", rows[0])
                        self.assertTrue(any(name.startswith("cusum") for name in rows[0]))


if __name__ == "__main__":
    unittest.main()
