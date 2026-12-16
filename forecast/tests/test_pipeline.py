"""Cross-check the saved reports against the underlying weekly results."""

import unittest
from pathlib import Path

import nbformat
import pandas as pd

from build_report import BOOK, SCRIPT, python_copy, reading_copy
from hourly_forecast.forecasting import week_hours


class ReportChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = nbformat.read(BOOK, as_version=4)
        cls.html = BOOK.with_suffix(".html").read_text(encoding="utf-8")
        folder = Path(__file__).resolve().parents[2] / "outputs"
        cls.ledger = pd.read_csv(folder / "weekly_backtest_2024.csv", parse_dates=["monday"])
        cls.scored = cls.ledger.loc[cls.ledger.status.isin(["scored", "scored_with_gaps"])]

    def test_all_cells_ran_and_exports_match(self):
        nbformat.validate(self.book)
        cells = [cell for cell in self.book.cells if cell.cell_type == "code"]
        self.assertEqual([c.execution_count for c in cells], list(range(1, len(cells) + 1)))
        self.assertFalse(any(o.output_type == "error" for c in cells for o in c.outputs))
        self.assertEqual(self.html, reading_copy(self.book))
        self.assertEqual(SCRIPT.read_text(encoding="utf-8"), python_copy(self.book))
        self.assertEqual(self.html.count("data:image/png;base64,"), 8)

    def test_backtest_coverage(self):
        self.assertEqual(len(self.ledger), 52)
        self.assertEqual(len(self.scored), 51)
        skipped = self.ledger.loc[self.ledger.status == "skipped_target", "monday"]
        self.assertEqual(skipped.tolist(), [pd.Timestamp("2024-02-05")])
        self.assertEqual(self.scored.status.eq("scored_with_gaps").sum(), 2)
        hours = sum(len(week_hours(week)) for week in self.scored.monday)
        self.assertEqual(hours, 8568)
        self.assertIn(f"{hours:,} hours", self.html)

    def test_weekly_scores(self):
        observed = self.scored.actual_mw
        err = (observed - self.scored.daily_peak_mw).abs()
        baseline = (observed - self.scored.baseline_mw).abs()
        for value in [f"{err.mean():,.1f} MW", f"{baseline.mean():,.1f} MW",
                      f"{(err / observed).mean():.2%}", f"{1 - err.mean()/baseline.mean():.1%}"]:
            self.assertIn(value, self.html)
        self.assertIn(f"{(err < baseline).sum()} of {len(err)} weeks", self.html)

    def test_peak_week_error_share(self):
        largest = self.scored.nlargest(5, "actual_mw")
        errors = self.scored.actual_mw - self.scored.daily_peak_mw
        share = errors.loc[largest.index].abs().sum() / errors.abs().sum()
        self.assertIn(f"{share:.1%} of the total absolute error", self.html)
        self.assertIn(f"{errors.max():,.1f} MW", self.html)

    def test_forecast_week_is_disjoint_from_scoring_gaps(self):
        scored = set(self.scored.monday)
        omitted = set(self.ledger.loc[~self.ledger.status.str.startswith("scored"), "monday"])
        self.assertTrue(scored.isdisjoint(omitted))
        self.assertNotIn(pd.Timestamp("2024-12-30"), set(self.ledger.monday))


if __name__ == "__main__":
    unittest.main()
