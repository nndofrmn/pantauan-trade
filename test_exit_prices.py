import unittest

from trade_simulation import exit_on_bar


class ExitOnBarTests(unittest.TestCase):
    def test_long_target_gap_fills_at_open(self):
        self.assertEqual(
            exit_on_bar("long", 112, 115, 108, 90, 110),
            (112, "target"),
        )

    def test_short_target_gap_fills_at_open(self):
        self.assertEqual(
            exit_on_bar("short", 88, 92, 85, 110, 90),
            (88, "target"),
        )

    def test_intrabar_stop_still_precedes_target(self):
        self.assertEqual(
            exit_on_bar("long", 100, 112, 88, 90, 110),
            (90, "stop"),
        )

    def test_intrabar_target_fills_at_target(self):
        self.assertEqual(
            exit_on_bar("long", 100, 112, 95, 90, 110),
            (110, "target"),
        )


if __name__ == "__main__":
    unittest.main()
