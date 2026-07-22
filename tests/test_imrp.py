from __future__ import annotations

from datetime import date
import unittest

from src.fetch_imrp import _delivery_starts_utc


class ImrpClockTests(unittest.TestCase):
    def test_short_clock_day_is_23_absolute_hours(self) -> None:
        starts = _delivery_starts_utc(date(2026, 3, 29), 23)
        self.assertEqual(len(starts), 23)
        self.assertEqual(starts[0].isoformat(), "2026-03-28T23:00:00+00:00")
        self.assertEqual(starts[-1].isoformat(), "2026-03-29T21:00:00+00:00")

    def test_long_clock_day_is_25_absolute_hours(self) -> None:
        starts = _delivery_starts_utc(date(2025, 10, 26), 25)
        self.assertEqual(len(starts), 25)
        self.assertEqual(starts[0].isoformat(), "2025-10-25T22:00:00+00:00")
        self.assertEqual(starts[-1].isoformat(), "2025-10-26T22:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
