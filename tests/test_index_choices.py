"""Small fixtures for the independent audit. The full panel runs via its CLI."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify_index_choices.py"))


def row(name, v, *requirements):
    return {"project": name, "version": v, "requires_dist": requirements,
            "requires_python": ">=3.8", "yanked": False}


class ChoiceTests(unittest.TestCase):
    def test_late_constraint_and_target_markers(self):
        pool = audit["build_pool"]([
            row("root", "1", "a", "z; python_version < '3.12' and sys_platform == 'linux'",
                "other; extra == 'test'"),
            row("a", "1"), row("a", "2"), row("z", "1", "a<2"),
        ])
        self.assertEqual(audit["enumerate_choices"](pool, "root"),
                         (1, {"root": "1", "a": "1", "z": "1"}))

    def test_maxima_can_be_mutually_incompatible(self):
        pool = audit["build_pool"]([row("root", "1", "a==2"), row("root", "2", "a==1"),
                                    row("a", "1"), row("a", "2")])
        with self.assertRaisesRegex(ValueError, "simultaneous maximum"):
            audit["enumerate_choices"](pool, "root")
        self.assertEqual(audit["enumerate_choices"](pool, "root", "1"),
                         (1, {"root": "1", "a": "2"}))

    def test_inventory_membership_required(self):
        self.assertEqual(audit["historical_row"](audit["INDEX"])["version"], "4.16.0")
        with patch.object(Path, "read_text", return_value=""):
            with self.assertRaisesRegex(ValueError, "before.tsv"):
                audit["historical_row"](audit["INDEX"])

    def test_reject_duplicate_query_or_wrong_choice(self):
        choice = {"p": "1"}
        cold = {"cold": {"status": "resolved", "selection": choice}}
        q = {"project": "p", "pin": None, "old": cold, "new": cold}
        expected = {("p", None): (choice, choice), ("p", "1"): (choice, choice)}
        report = {"environment": audit["ENV"], "queries": [q, q]}
        with self.assertRaisesRegex(ValueError, "duplicate query"):
            audit["check_report"](report, expected)
        report["queries"][1] = {**q, "pin": "1"}
        expected["p", "1"] = (choice, {"p": "2"})
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            audit["check_report"](report, expected)
