# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Rule 9: COALESCE(x, 0) + y vs COALESCE(x + y, 0)."""

from __future__ import annotations

import sqlite3
import unittest

from sql_rewrite_scorecard.gate import scan_sql_text


def _scan(schema: str, query: str):
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema)
        return scan_sql_text(conn, query, rules="rule09")
    finally:
        conn.close()


class TestRule09CoalesceAddition(unittest.TestCase):
    def test_alias_and_reversed_addition(self) -> None:
        for call in ("IFNULL", '"ifnull"', "COALESCE", '"coalesce"'):
            for expr in (f"{call}(a.x, 0) + b.y", f"b.y + {call}(a.x, 0)"):
                for constraint, join, allowed in (
                    ("", "JOIN", False),
                    ("NOT NULL", "JOIN", True),
                    ("NOT NULL", "LEFT JOIN", False),
                ):
                    with self.subTest(expr=expr, constraint=constraint, join=join):
                        schema = f"CREATE TABLE a(x INT NOT NULL); CREATE TABLE b(y INT {constraint});"
                        findings = _scan(schema, f"SELECT 1, {expr} FROM a {join} b ON a.x = b.y;")
                        self.assertEqual(len(findings), 1)
                        self.assertEqual(findings[0].allowed, allowed)

    def test_reversed_nullable_argument_and_non_matches(self) -> None:
        schema = "CREATE TABLE t (x INT, y INT NOT NULL);"
        report = _scan(schema, "SELECT y + IFNULL(x, 0) FROM t;")
        self.assertEqual(report[0].lean_theorem, "rule09_unsound_nullable")
        for expr in ("y + IFNULL(x, 1)", "y - COALESCE(x, 0)", "y + COALESCE(x, 0, 1)"):
            self.assertFalse(_scan(schema, f"SELECT {expr} FROM t;"))

    def test_both_not_null_allowed(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT NOT NULL);"
        report = _scan(schema, "SELECT COALESCE(x, 0) + y FROM t;")
        self.assertEqual(len(report), 1)
        f = report[0]
        self.assertTrue(f.allowed)
        self.assertEqual(f.rule, "rule09")
        self.assertEqual(f.lean_theorem, "rule09_sound_not_null")

    def test_grouping_sets_that_create_subtotals_are_blocked(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT NOT NULL);"
        for grouping in (
            "GROUP BY y, ROLLUP(x)",
            "GROUP BY CUBE(x, y)",
            "GROUP BY GROUPING SETS ((x, y), (y))",
        ):
            with self.subTest(grouping=grouping):
                report = _scan(schema, f"SELECT COALESCE(x, 0) + y FROM t {grouping};")
                self.assertEqual(len(report), 1)
                self.assertFalse(report[0].allowed)
                self.assertEqual(report[0].lean_theorem, "rule09_unsound_nullable")

    def test_plain_group_by_remains_allowed(self) -> None:
        report = _scan(
            "CREATE TABLE t (x INT NOT NULL, y INT NOT NULL);",
            "SELECT COALESCE(x, 0) + y FROM t GROUP BY x, y;",
        )
        self.assertEqual(len(report), 1)
        self.assertTrue(report[0].allowed)


    def test_nullable_first_operand_blocked(self) -> None:
        schema = "CREATE TABLE t (x INT, y INT NOT NULL);"
        report = _scan(schema, "SELECT COALESCE(x, 0) + y FROM t;")
        self.assertEqual(len(report), 1)
        f = report[0]
        self.assertFalse(f.allowed)
        self.assertEqual(f.lean_theorem, "rule09_unsound_nullable")

    def test_nullable_second_operand_blocked(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT);"
        report = _scan(schema, "SELECT COALESCE(x, 0) + y FROM t;")
        self.assertEqual(len(report), 1)
        f = report[0]
        self.assertFalse(f.allowed)
        self.assertEqual(f.lean_theorem, "rule09_unsound_second_null")

    def test_outer_join_null_extended_operand_blocked(self) -> None:
        schema = (
            "CREATE TABLE a (id INT NOT NULL, x INT NOT NULL);"
            "CREATE TABLE b (id INT NOT NULL, y INT NOT NULL);"
        )
        query = "SELECT COALESCE(a.x, 0) + b.y FROM a LEFT JOIN b ON a.id = b.id;"
        report = _scan(schema, query)
        self.assertEqual(len(report), 1)
        f = report[0]
        self.assertFalse(f.allowed)
        self.assertEqual(f.lean_theorem, "rule09_unsound_second_null")

    def test_null_literals_and_expressions_fail_closed(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT NOT NULL);"
        r1 = _scan(schema, "SELECT COALESCE(NULL, 0) + y FROM t;")
        self.assertFalse(r1[0].allowed)
        self.assertEqual(r1[0].lean_theorem, "rule09_unsound_nullable")

        r2 = _scan(schema, "SELECT COALESCE(x, 0) + NULL FROM t;")
        self.assertFalse(r2[0].allowed)
        self.assertEqual(r2[0].lean_theorem, "rule09_unsound_second_null")

        r3 = _scan(schema, "SELECT COALESCE(x + 1, 0) + y FROM t;")
        self.assertFalse(r3[0].allowed)
        self.assertEqual(r3[0].lean_theorem, "rule09_unsound_nullable")

    def test_ifnull_and_reversed_forms_match_sqlite(self) -> None:
        forms = (
            ("IFNULL(x, 0) + y", "IFNULL(x + y, 0)"),
            ('"ifnull"(x, 0) + y', '"ifnull"(x + y, 0)'),
            ("y + COALESCE(x, 0)", "COALESCE(y + x, 0)"),
            ("y + IFNULL(x, 0)", "IFNULL(y + x, 0)"),
            ("y + [IfNull](x, 0)", "[IfNull](y + x, 0)"),
        )
        rows = "INSERT INTO r VALUES (NULL, 6), (20, NULL);"
        for before, after in forms:
            with self.subTest(form=before):
                conn = sqlite3.connect(":memory:")
                self.addCleanup(conn.close)
                conn.executescript("CREATE TABLE r (x INT, y INT);" + rows)
                self.assertEqual(conn.execute(f"SELECT {before} FROM r").fetchall(), [(6,), (None,)])
                self.assertEqual(conn.execute(f"SELECT {after} FROM r").fetchall(), [(0,), (0,)])
                for schema, theorem in (
                    ("x INT, y INT NOT NULL", "rule09_unsound_nullable"),
                    ("x INT NOT NULL, y INT", "rule09_unsound_second_null"),
                    ("x INT NOT NULL, y INT NOT NULL", "rule09_sound_not_null"),
                ):
                    finding, = _scan(f"CREATE TABLE r ({schema});", f"SELECT {before} FROM r;")
                    self.assertEqual(finding.lean_theorem, theorem)
                    self.assertEqual(finding.allowed, theorem == "rule09_sound_not_null")
                    self.assertEqual((finding.outer_column, finding.inner_column), ("r.x", "r.y"))

    def test_ifnull_and_reversed_forms_on_null_extended_columns_blocked(self) -> None:
        schema = (
            "CREATE TABLE a (id INT NOT NULL, x INT NOT NULL);"
            "CREATE TABLE b (id INT NOT NULL, y INT NOT NULL);"
        )
        for expr, theorem in (
            ("IFNULL(a.x, 0) + b.y", "rule09_unsound_second_null"),
            ("b.y + COALESCE(a.x, 0)", "rule09_unsound_second_null"),
            ("a.x + IFNULL(b.y, 0)", "rule09_unsound_nullable"),
        ):
            with self.subTest(expr=expr):
                finding, = _scan(schema, f"SELECT {expr} FROM a LEFT JOIN b ON a.id = b.id;")
                self.assertFalse(finding.allowed)
                self.assertEqual(finding.lean_theorem, theorem)

    def test_reversed_operand_ends_at_the_clause(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT NOT NULL, z INT);"
        for query in (
            "SELECT DISTINCT y + COALESCE(x, 0) FROM t;",
            "SELECT z, y + COALESCE(x, 0) FROM t;",
            "SELECT z FROM t WHERE z IS NULL OR y + COALESCE(x, 0) > 1;",
            "SELECT z FROM t WHERE z BETWEEN y + COALESCE(x, 0) AND 9;",
            "SELECT CASE WHEN y + COALESCE(x, 0) > 1 THEN z END FROM t;",
            "SELECT z FROM t ORDER BY y + COALESCE(x, 0);",
            "SELECT ABS((y) + COALESCE(x, 0)) FROM t;",
        ):
            with self.subTest(query=query):
                finding, = _scan(schema, query)
                self.assertTrue(finding.allowed)
                self.assertEqual(finding.inner_column, "t.y")

    def test_reversed_form_fails_closed(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT NOT NULL, z INT, j TEXT NOT NULL, offset INT);"
        for query in (
            "SELECT NULL + COALESCE(x, 0) FROM t;",
            "SELECT z * y + COALESCE(x, 0) FROM t;",
            "SELECT z - y + COALESCE(x, 0) FROM t;",
            "SELECT z + y + COALESCE(x, 0) FROM t;",
            "SELECT CASE WHEN y > 1 THEN z END + COALESCE(x, 0) FROM t;",
            "SELECT CASE WHEN y > 1 THEN z END - 2 + COALESCE(x, 0) FROM t;",
            "SELECT CASE WHEN y > 1 THEN z ELSE 1 END + 2 + IFNULL(x, 0) FROM t;",
            "SELECT offset - 1 + COALESCE(x, 0) FROM t;",
            "SELECT j ->> '$.a' + COALESCE(x, 0) FROM t;",
            "SELECT j -> '$.a' + COALESCE(x, 0) FROM t;",
            "SELECT z IN (y) + COALESCE(x, 0) FROM t;",
            "SELECT z LIKE y + COALESCE(x, 0) FROM t;",
        ):
            with self.subTest(query=query):
                finding, = _scan(schema, query)
                self.assertFalse(finding.allowed)
                self.assertEqual(finding.lean_theorem, "rule09_unsound_second_null")

    def test_calls_that_are_not_an_operand_of_the_addition(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT NOT NULL);"
        for expr in (
            "+COALESCE(x, 0)",
            "y * +COALESCE(x, 0)",
            "y - +COALESCE(x, 0)",
            "y + COALESCE(x, 1)",
            "y + COALESCE(x, 0) * 2",
            "y + COALESCE(x, 0) / 2",
            "y + COALESCE(x, 0) % 2",
            "y + COALESCE(x, 0) DIV 2",
            "y + COALESCE(x, 0) || 'a'",
            "y + COALESCE(x, 0) -> 'a'",
            "2 * IFNULL(x, 0) + y",
            "y - COALESCE(x, 0) + y",
            "-IFNULL(x, 0) + y",
            "'a' || COALESCE(x, 0) + y",
            "'{}' ->> COALESCE(x, 0) + y",
        ):
            with self.subTest(expr=expr):
                self.assertEqual(_scan(schema, f"SELECT {expr} FROM t;"), [])

    def test_looser_operators_beside_the_addition(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT NOT NULL);"
        for expr in ("1 | COALESCE(x, 0) + y", "9 >> y + COALESCE(x, 0)", "y + COALESCE(x, 0) & 1"):
            with self.subTest(expr=expr):
                finding, = _scan(schema, f"SELECT {expr} FROM t;")
                self.assertTrue(finding.allowed)

    def test_the_reason_names_the_form_in_the_query(self) -> None:
        finding, = _scan("CREATE TABLE t (x INT, y INT NOT NULL);", "SELECT y + IFNULL(x, 0) FROM t;")
        self.assertIn("y + IFNULL(x, 0) diverges from IFNULL(y + x, 0)", finding.reason)

    def test_both_sides_of_the_call_are_checked(self) -> None:
        schema = "CREATE TABLE t (x INT NOT NULL, y INT, z INT NOT NULL);"
        report = _scan(schema, "SELECT y + COALESCE(x, 0) + z FROM t;")
        self.assertEqual([(f.inner_column, f.allowed) for f in report], [("t.y", False), ("t.z", True)])

    def test_nullable_first_term_of_three_blocked(self) -> None:
        schema = "CREATE TABLE a (id INT, x INT); CREATE TABLE b (id INT, y INT NOT NULL, z INT NOT NULL);"
        report = _scan(schema, "SELECT a.x + COALESCE(b.y, 0) + b.z FROM a JOIN b ON a.id = b.id;")
        self.assertEqual([(f.inner_column, f.allowed) for f in report], [("a.x", False), ("b.z", True)])


if __name__ == "__main__":
    unittest.main()

