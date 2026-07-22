from __future__ import annotations

from pathlib import Path
import unittest

from src.export_outputs import build_snapshot, load_data, validate_readme


class ReproducibilityTests(unittest.TestCase):
    def test_readme_snapshot_matches_committed_csv(self) -> None:
        snapshot = build_snapshot(load_data())
        validate_readme(snapshot)
        self.assertEqual(snapshot["aligned_hours"], 17_472)
        self.assertEqual(snapshot["delivery_date_clusters"], 728)
        self.assertEqual(snapshot["forecasts_selected_after_gate"], 0)

    def test_walkthrough_uses_current_headline(self) -> None:
        walkthrough_path = Path(__file__).resolve().parents[1] / "docs" / "walkthrough.md"
        walkthrough = " ".join(
            walkthrough_path.read_text(encoding="utf-8").split()
        )
        for fact in ("£3.46/MWh", "£3.13", "0.339 R²", "728 delivery-date clusters"):
            self.assertIn(fact, walkthrough)


if __name__ == "__main__":
    unittest.main()
