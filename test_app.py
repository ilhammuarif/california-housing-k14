import json
import unittest
import numpy as np
from streamlit.testing.v1 import AppTest
from housing import ROOT, FEATURES, dataset, predict, parse_csv, validate


class HousingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.report, cls.folds = dataset()
        cls.sample = cls.data.loc[:9, FEATURES]

    def test_scores(self):
        ref = json.loads((ROOT / "colab.json").read_text())
        actual = self.folds.groupby("model").mean()
        self.assertEqual(self.folds.shape, (35, 5))
        self.assertEqual(len(ref), 6)
        self.assertEqual(self.report["winner"], "HistGradientBoosting")
        self.assertAlmostEqual(self.report["demo"], 157513.13, places=2)
        self.assertAlmostEqual(actual.loc["Spasial", "R2"], .67237, places=5)
        for name, metrics in ref.items():
            for key in ("MAE", "RMSE", "R2"):
                tolerance = .3 if name == "SVR" and key != "R2" else .00001
                self.assertAlmostEqual(actual.loc[name, key], metrics[key], delta=tolerance)
        for values in self.report["split"].values():
            self.assertTrue(0 < values["train"] <= 1)
        self.assertAlmostEqual(self.report["split"]["Setelah optimasi"]["train"], .96933, places=5)

    def test_csv(self):
        raw = self.sample.to_csv(index=False).encode()
        frame = parse_csv(raw, self.data)
        frame.loc[0, "total_bedrooms"] = np.nan
        result = predict(frame, self.data, self.report)
        self.assertTrue(np.isfinite(result.prediksi_usd).all())
        self.assertEqual(len(result), 10)
        for bad in [self.sample.assign(longitude=np.inf), self.sample.assign(ocean_proximity="BARU"),
                    self.sample.assign(total_rooms=-1), self.sample.assign(total_bedrooms=999999),
                    self.sample.assign(median_income="=A1"), self.sample.assign(ID=5), self.sample.iloc[:0]]:
            with self.assertRaises(ValueError):
                validate(bad, self.data)
        for bad in [b"wrong", b"", b"x" * 2000001, b"\x80"]:
            with self.assertRaises(ValueError):
                parse_csv(bad, self.data)

    def test_pages(self):
        src = (ROOT / "app.py").read_text(encoding="utf8")
        for name in ["home", "eda", "prep", "metrics", "predict", "batch", "about"]:
            with self.subTest(page=name):
                app = AppTest.from_string(src.replace("current.run()", f"pages['{name}']._page()"),
                                          default_timeout=30).run()
                self.assertFalse(app.exception)
                sidebar = " ".join(item.proto.body for item in app.sidebar.get("html"))
                main = " ".join(item.proto.body for item in app.main.get("html"))
                self.assertIn("Dosen pengampu", sidebar)
                self.assertIn("Farizi Ilham S.Kom., M.Kom.", sidebar)
                if name == "about":
                    self.assertTrue(any("Farizi Ilham S.Kom., M.Kom." in item.value for item in app.caption))
                for text in ("Kelompok 14", "05TPLE012", "Ilham Mu'arif", "241011401801",
                             "Nacodeus Sipahutar", "241011403091"):
                    self.assertIn(text, sidebar)
                    if name in ("home", "about"):
                        self.assertIn(text, main)
                if name == "home":
                    self.assertEqual([m.value for m in app.metric], ["20.640", "US$ 179.700", "US$ 47.789", "0,82835"])
                    for zone, count in [("ISLAND", "5"), ("INLAND", "6.551"), ("Semua", "20.640")]:
                        app.selectbox(key="home_zone").select(zone).run()
                        self.assertTrue(any(f"dari {count} wilayah" in c.value for c in app.caption))
                        self.assertFalse(app.exception)
                if name == "prep":
                    paragraphs = [item.value for item in app.markdown]
                    self.assertTrue(any("158,39 USD" in text for text in paragraphs))
                    self.assertFalse(any(text.count("$") > 1 for text in paragraphs))
                if name == "predict":
                    self.assertTrue(any("sebelum dan sesudah perubahan" in c.value for c in app.caption))
                    app.button[0].click().run()
                    self.assertEqual(app.metric[0].value, "US$ 156.963,48")
                    self.assertTrue(app.info)
                    app.button[1].click().run()
                    self.assertIn("Tetap", app.metric[2].label)
                    self.assertEqual(app.metric[2].value, "US$ 0,00")
                    self.assertFalse(app.table)
                    self.assertFalse(app.expander)
                    income = next(item for item in app.number_input if item.label == "Pendapatan median")
                    income.set_value(3.8542)
                    app.button[1].click().run()
                    self.assertEqual(app.metric[0].value, "US$ 156.963,48")
                    self.assertEqual(app.table[0].value.loc["Pendapatan median"].tolist(), ["2,8542", "3,8542"])
                    self.assertEqual(app.table[0].value.index.name, "Variabel")
                    self.assertEqual(app.expander[0].label, "Variabel yang diubah (1)")
                    self.assertIn("Naik 28,02%", app.metric[2].label)
                    self.assertEqual(app.metric[1].value, "US$ 200.949,58")
                    self.assertEqual(app.metric[2].value, "US$ 43.986,10")
                    self.assertEqual(app.get("download_button")[0].label, "Unduh perbandingan CSV")
                    next(item for item in app.number_input if item.label == "Pendapatan median").set_value(1.8542)
                    app.button[1].click().run()
                    self.assertIn("Turun 4,09%", app.metric[2].label)
                    self.assertEqual(app.metric[2].value, "US$ 6.418,64")
                    app.selectbox[1].select("INLAND")
                    app.button[1].click().run()
                    self.assertEqual(len(app.table[0].value), 2)
                    self.assertEqual(app.expander[0].label, "Variabel yang diubah (2)")
                    next(item for item in app.number_input if item.label == "Kamar tidur").set_value(4000)
                    app.button[1].click().run()
                    self.assertIn("Kamar tidur", app.error[0].value)
                    self.assertFalse(app.metric)
                    app.selectbox[0].select("Pedalaman").run()
                    app.button[1].click().run()
                    self.assertEqual(app.metric[2].value, "US$ 0,00")
                if name == "batch":
                    app.checkbox[0].check().run()
                    self.assertEqual(len(app.dataframe[0].value), 10)
                if name == "eda":
                    app.toggle[0].set_value(True).run()
                    app.selectbox[0].select("ISLAND").run()
                    self.assertEqual(app.metric[0].value, "5")
                if name == "metrics":
                    app.radio[0].set_value("MAE").run()
                    self.assertIn("Random Forest", app.subheader[0].value)
                    app.radio[0].set_value("R2").run()
                    self.assertIn("HistGradientBoosting", app.subheader[0].value)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)


if __name__ == "__main__":
    unittest.main()
