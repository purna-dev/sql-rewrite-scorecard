# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Rule 9: COALESCE(x, 0) + y equivalence to COALESCE(x + y, 0), also with IFNULL and as y + COALESCE(x, 0)."""

from __future__ import annotations

import sqlite3

from sql_rewrite_scorecard.ast_visitors import parse_bare_column_ref
from sql_rewrite_scorecard.models import JoinNode, QueryFinding, Token
from sql_rewrite_scorecard.nullability import (
    inspect_column_nullability,
    is_nonnull_literal,
    is_shadowed_bool_column,
)
from sql_rewrite_scorecard.tokens import (
    LHS_BOUNDARY_WORDS,
    find_matching_paren,
    format_tokens,
    is_function_call,
    is_null_literal,
    is_punct,
    is_subquery_tokens,
    is_word,
    split_top_level_commas,
    unwrap_parens,
)

_RHS_STOP_WORDS = frozenset(
    {
        "AS",
        "FROM",
        "WHERE",
        "GROUP",
        "HAVING",
        "ORDER",
        "LIMIT",
        "OFFSET",
        "UNION",
        "INTERSECT",
        "EXCEPT",
        "AND",
        "OR",
        "THEN",
        "ELSE",
        "END",
        "WHEN",
        "ON",
        "USING",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "FULL",
        "CROSS",
    }
)
_RHS_STOP_PUNCTS = frozenset({",", ")", ";", "=", "<>", "!=", "<", "<=", ">", ">="})
# Words that stand right before an operand and can never be the end of one, as END and OFFSET can.
# Any other word becomes part of the operand, which blocks.
_LHS_STOP_WORDS = LHS_BOUNDARY_WORDS | {"FROM", "LIMIT", "BY", "BETWEEN", "IS", "ESCAPE", "RETURNING"}
_LHS_STOP_PUNCTS = (_RHS_STOP_PUNCTS - {")"}) | {"("}
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%", "^", "|", "&", "~"})
_NULL_INTRODUCING_GROUPING = frozenset({"ROLLUP", "CUBE"})


def _has_null_introducing_grouping(tokens: list[Token]) -> bool:
    """Whether a top-level GROUP BY can synthesize NULL subtotal rows."""
    depth = 0
    in_group_by = False
    idx = 0
    while idx < len(tokens):
        kind, value = tokens[idx]
        if kind == "PUNCT" and value == "(":
            depth += 1
        elif kind == "PUNCT" and value == ")":
            depth = max(depth - 1, 0)
        if depth == 0 and is_word(tokens, idx, "GROUP") and is_word(tokens, idx + 1, "BY"):
            in_group_by = True
            idx += 2
            continue
        if in_group_by and depth == 0 and kind == "WORD":
            upper = value.upper()
            if upper in _NULL_INTRODUCING_GROUPING:
                return True
            if upper == "GROUPING" and is_word(tokens, idx + 1, "SETS"):
                return True
            if upper in {"HAVING", "ORDER", "LIMIT", "OFFSET", "UNION", "INTERSECT", "EXCEPT"}:
                in_group_by = False
        idx += 1
    return False


def _extract_rhs_operand(tokens: list[Token], start: int) -> tuple[list[Token], int]:
    """Slice the right-hand operand after '+' until a clause or expression boundary."""
    idx = start
    end = len(tokens)
    depth = 0
    while idx < end:
        kind, val = tokens[idx]
        if kind == "PUNCT" and val == "(":
            depth += 1
        elif kind == "PUNCT" and val == ")":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0:
            if kind in ("PUNCT", "OTHER", "OP") and val in _RHS_STOP_PUNCTS:
                break
            if kind == "WORD" and val.upper() in _RHS_STOP_WORDS:
                break
        idx += 1
    return tokens[start:idx], idx


def _extract_lhs_operand(tokens: list[Token], plus_idx: int) -> list[Token]:
    """Slice the left-hand operand of the '+' at plus_idx, or nothing if that '+' is a sign."""
    if _is_operator(tokens, plus_idx - 1, _ARITHMETIC):
        return []
    start, depth = plus_idx, 0
    while start > 0:
        kind, val = tokens[start - 1]
        if kind == "PUNCT" and val == ")":
            depth += 1
        elif depth and kind == "PUNCT" and val == "(":
            depth -= 1
        elif depth == 0:
            if kind in ("PUNCT", "OTHER", "OP") and val in _LHS_STOP_PUNCTS and not _ends_json_arrow(tokens, start - 1):
                break
            if kind == "WORD" and val.upper() in _LHS_STOP_WORDS:
                break
        start -= 1
    return tokens[start:plus_idx]


def _is_operator(tokens: list[Token], idx: int, operators: frozenset[str]) -> bool:
    return 0 <= idx < len(tokens) and tokens[idx][0] == "OTHER" and tokens[idx][1] in operators


def _ends_json_arrow(tokens: list[Token], idx: int) -> bool:
    """Whether the token at idx is the last one of -> or ->>."""
    vals = [val for _, val in tokens[max(idx - 2, 0) : idx + 1]]
    return vals[-2:] == ["-", ">"] or vals == ["-", ">", ">"]


def _belongs_to_operator_before(tokens: list[Token], idx: int) -> bool:
    """Whether the operand at idx is taken by the operator before it, as in 2 * x + y and z - x + y."""
    if idx < 1 or _is_operator(tokens, idx - 1, frozenset({"-", "*", "/", "%", "^", "~"})):
        return idx > 0
    return [val for _, val in tokens[max(idx - 2, 0) : idx]] == ["|", "|"] or _ends_json_arrow(tokens, idx - 1)


def _binds_tighter_than_plus(tokens: list[Token], idx: int) -> bool:
    """Whether the operator at idx takes the operand before it first: * / % ^ DIV MOD || -> ->>."""
    if _is_operator(tokens, idx, frozenset({"*", "/", "%", "^"})) or is_word(tokens, idx, "DIV", "MOD"):
        return True
    return [val for _, val in tokens[idx : idx + 2]] in (["|", "|"], ["-", ">"])


def _check_operand(
    conn: sqlite3.Connection,
    expr_tokens: list[Token],
    node: JoinNode,
    tables: dict[str, str],
    columns: dict[str, dict[str, str]],
    *,
    role: str,
    forms: tuple[str, str],
) -> tuple[bool, str, str, str]:
    """Return (is_safe, label, theorem_if_blocked, reason_if_blocked)."""
    before, after = forms
    unwrapped = unwrap_parens(expr_tokens)
    theorem = "rule09_unsound_nullable" if role == "first" else "rule09_unsound_second_null"
    if not unwrapped:
        return False, "", theorem, f"Blocked: missing operand in {before}."
    if is_null_literal(unwrapped):
        return (
            False,
            "NULL",
            theorem,
            f"Blocked: {role} operand is literal NULL; {before} diverges from {after}.",
        )
    if is_nonnull_literal(unwrapped, node, tables, columns):
        return True, format_tokens(unwrapped), "", ""
    col_ref = is_shadowed_bool_column(unwrapped, node, tables, columns) or parse_bare_column_ref(unwrapped)
    if col_ref is None:
        label = format_tokens(unwrapped)
        return (
            False,
            label,
            theorem,
            (
                f"Blocked: {label} is an expression whose non-nullability cannot be verified "
                f"against the schema; {before} may diverge from {after}."
            ),
        )
    info = inspect_column_nullability(conn, col_ref, node, tables, columns)
    if info.error is not None:
        return False, info.label, theorem, info.error
    if not info.is_not_null:
        return (
            False,
            info.label,
            theorem,
            f"Blocked: {info.label} is nullable; {before} diverges from {after} when NULL.",
        )
    if info.is_null_extended:
        return (
            False,
            info.label,
            theorem,
            (
                f"Blocked: {info.label} can be null-extended by an outer join; "
                f"{before} diverges from {after} on unmatched rows."
            ),
        )
    return True, info.label, "", ""


def _judge(
    conn: sqlite3.Connection,
    x_tokens: list[Token],
    y_tokens: list[Token],
    node: JoinNode,
    tables: dict[str, str],
    columns: dict[str, dict[str, str]],
    forms: tuple[str, str],
) -> tuple[str, str, bool, str, str]:
    """Return (x label, y label, allowed, theorem, reason) for one addition."""
    x_ok, x_label, x_theorem, x_reason = _check_operand(
        conn, x_tokens, node, tables, columns, role="first", forms=forms
    )
    y_ok, y_label, y_theorem, y_reason = _check_operand(
        conn, y_tokens, node, tables, columns, role="second", forms=forms
    )
    if not x_ok:
        return x_label, y_label, False, x_theorem, x_reason
    if not y_ok:
        return x_label, y_label, False, y_theorem, y_reason
    reason = (
        f"Allowed: both {x_label} and {y_label} are NOT NULL and not "
        f"null-extended by an outer join; {forms[0]} equals {forms[1]}."
    )
    return x_label, y_label, True, "rule09_sound_not_null", reason


def check_rule09_coalesce_add(
    conn: sqlite3.Connection,
    branch_tokens: list[Token],
    node: JoinNode,
    tables: dict[str, str],
    columns: dict[str, dict[str, str]],
    *,
    source: str,
    stmt_index: int,
    line: int,
    stmt_sql: str,
) -> list[QueryFinding]:
    """Check Rule 9: COALESCE(x, 0) + y equivalence to COALESCE(x + y, 0), in either order and with IFNULL."""
    findings: list[QueryFinding] = []
    plus = frozenset({"+"})
    grouping_can_introduce_null = _has_null_introducing_grouping(branch_tokens)
    pos, total = 0, len(branch_tokens)
    while pos < total:
        if is_punct(branch_tokens, pos, "("):
            close_pos = find_matching_paren(branch_tokens, pos)
            if is_subquery_tokens(branch_tokens[pos + 1 : close_pos]):
                pos = close_pos + 1
                continue
        name = next((n for n in ("COALESCE", "IFNULL") if is_function_call(branch_tokens, pos, n)), None)
        if name is None:
            pos += 1
            continue
        close_idx = find_matching_paren(branch_tokens, pos + 1)
        args = split_top_level_commas(branch_tokens[pos + 2 : close_idx])
        next_pos = close_idx + 1
        if len(args) == 2 and [val for _, val in unwrap_parens(args[1])] == ["0"]:
            additions: list[tuple[list[Token], tuple[str, str]]] = []
            if _is_operator(branch_tokens, pos - 1, plus) and not _binds_tighter_than_plus(branch_tokens, next_pos):
                lhs_tokens = _extract_lhs_operand(branch_tokens, pos - 1)
                additions.append((lhs_tokens, (f"y + {name}(x, 0)", f"{name}(y + x, 0)")))
            if _is_operator(branch_tokens, next_pos, plus) and not _belongs_to_operator_before(branch_tokens, pos):
                rhs_tokens, rhs_end = _extract_rhs_operand(branch_tokens, next_pos + 1)
                additions.append((rhs_tokens, (f"{name}(x, 0) + y", f"{name}(x + y, 0)")))
                next_pos = rhs_end if rhs_tokens else next_pos
            for y_tokens, forms in additions:
                if not y_tokens:
                    continue
                x_label, y_label, allowed, theorem, reason = _judge(
                    conn, args[0], y_tokens, node, tables, columns, forms
                )
                if allowed and grouping_can_introduce_null:
                    allowed = False
                    theorem = "rule09_unsound_nullable"
                    reason = (
                        "Blocked: ROLLUP, CUBE, or GROUPING SETS can null-extend "
                        "grouping columns in subtotal rows; the rewrite is not equivalent."
                    )
                findings.append(
                    QueryFinding(
                        source=source,
                        statement_index=stmt_index,
                        line=line,
                        outer_column=x_label,
                        inner_column=y_label,
                        allowed=allowed,
                        reason=reason,
                        query=stmt_sql,
                        rule="rule09",
                        lean_theorem=theorem,
                    )
                )
        pos = next_pos
    return findings

