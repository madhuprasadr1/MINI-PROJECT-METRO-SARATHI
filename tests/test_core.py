import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from metro_sarathi.core import contains, effective_capacity, error_metrics, gini, guidance, level_of, load_station, Router, ZoneState
from metro_sarathi.forecast import aggregate, examples, features, forecast_latest
from metro_sarathi.network import route
from metro_sarathi.simulate import simulate

ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def test_config_and_polygon(self):
        cfg = load_station(ROOT/"config/station.json")
        self.assertEqual(len(cfg["zones"]), 9)
        p = [[0, 0], [1, 0], [1, 1], [0, 1]]
        self.assertTrue(contains(p, .5, .5))
        self.assertTrue(contains(p, 0, .5))
        self.assertFalse(contains(p, 2, .5))

    def test_hysteresis(self):
        self.assertEqual(level_of(76, "Moderate"), "Moderate")
        self.assertEqual(level_of(81, "Moderate"), "Crowded")
        self.assertEqual(level_of(72, "Crowded"), "Crowded")
        self.assertEqual(level_of(69, "Crowded"), "Moderate")
        r = Router(.8, .15)
        self.assertEqual([r.update(x) for x in [.2, 1, .8, .6]],
                         ["detector", "density", "density", "detector"])
        state = ZoneState()
        state.update(40, 100)
        self.assertAlmostEqual(state.update(70, 100)[0], 49)

    def test_guidance(self):
        self.assertEqual(effective_capacity(120, 110, .4), 54)
        coaches = [{"capacity": 10, "load": 10, "alight_rate": 0},
                   {"capacity": 10, "load": 2, "alight_rate": 0}]
        g = guidance(coaches, [4, 3], [[0, 1], [1, 0]])
        self.assertEqual(g["probabilities"], [[0, 1], [0, 1]])
        # Two platform cameras feeding six coaches should distribute pressure without IndexError.
        six_coaches = [{"capacity": 40, "load": 10 * (i == 0), "alight_rate": 0.25} for i in range(6)]
        six_coaches[0] = {"capacity": 40, "load": 40, "alight_rate": 0}
        g2 = guidance(six_coaches, [30, 10], [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]])
        self.assertEqual(len(g2["probabilities"]), 2)
        self.assertEqual(g2["probabilities"][0][0], 0.0)
        self.assertAlmostEqual(sum(g2["probabilities"][0]), 1.0)
        self.assertAlmostEqual(gini([10, 10]), 0)
        self.assertAlmostEqual(gini([0, 10]), .5)
        self.assertEqual(error_metrics([1, 3], [2, 2])["mae"], 1)

    def test_forecast_windows(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        series = aggregate([(start+timedelta(minutes=i), "S", "Z", float(i), None) for i in range(40)])
        ex = list(examples(series, 5, "Asia/Kolkata"))
        self.assertEqual(len(ex), 24)
        self.assertEqual(len(features([1]*12, start)), 18)
        self.assertEqual(forecast_latest(series[("S", "Z")], None)["5"]["count"], 39)

    def test_route_and_simulation(self):
        nodes = [{"node_id": n, "station_code": n, "station_name": n} for n in "ABC"]
        edges = [{"source_node_id": a, "target_node_id": b, "total_time_min": t}
                 for a, b, t in [("A", "B", 2), ("B", "C", 2), ("A", "C", 9)]]
        self.assertEqual(route(nodes, edges, "A", "C")["nodes"], ["A", "B", "C"])
        self.assertEqual(simulate(42, "herding_aware", 20), simulate(42, "herding_aware", 20))


if __name__ == "__main__":
    unittest.main()
