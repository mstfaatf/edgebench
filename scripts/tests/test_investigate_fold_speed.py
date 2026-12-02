"""Tests for the pure op-matching helpers in investigate_fold_speed.py.

Only the identifier parsing and the cycle aggregation/diff are tested here;
the rest of the script creates real QNN NPU sessions and has no platform-
independent behavior to check.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from investigate_fold_speed import aggregate_by_logical_op, diff_op_cycles, logical_op_name


def test_logical_op_name_strips_token_and_opid():
    assert logical_op_name("/conv1/Conv_token_1:OpId_26 (cycles)") == "/conv1/Conv"


def test_logical_op_name_without_a_token_suffix():
    assert logical_op_name("input_QuantizeLinear:OpId_16 (cycles)") == "input_QuantizeLinear"


def test_logical_op_name_without_a_colon_is_returned_as_is():
    assert logical_op_name("Input OpId_2 (cycles)") == "Input OpId_2 (cycles)"


def test_logical_op_name_node_name_containing_token_like_text():
    # A node literally named ".../conv.0/conv.0.0/Conv", not a token suffix of a shorter name.
    assert logical_op_name("/features/features.1/conv/conv.0/conv.0.0/Conv_token_7:OpId_36 (cycles)") \
        == "/features/features.1/conv/conv.0/conv.0.0/Conv"


def test_aggregate_by_logical_op_sums_tokens_of_the_same_node():
    op_cycles = {
        "/conv1/Conv_token_1:OpId_26 (cycles)": 100.0,
        "/conv1/Conv_token_2:OpId_27 (cycles)": 50.0,
        "/conv2/Conv_token_1:OpId_28 (cycles)": 10.0,
    }
    assert aggregate_by_logical_op(op_cycles) == {"/conv1/Conv": 150.0, "/conv2/Conv": 10.0}


def test_diff_op_cycles_matches_shared_ops_and_keeps_unique_ones_separate():
    a = {"/conv1/Conv": 100.0, "/shared/Add": 10.0}
    b = {"/conv1/Conv": 80.0, "/shared/Add": 10.0, "/pad/Concat": 20.0}
    rows = diff_op_cycles(a, b)
    by_op = {r["op"]: r for r in rows}

    assert by_op["/conv1/Conv"]["delta"] == -20.0
    assert by_op["/shared/Add"]["delta"] == 0.0
    assert by_op["/pad/Concat"]["cycles_a"] is None
    assert by_op["/pad/Concat"]["cycles_b"] == 20.0
    assert by_op["/pad/Concat"]["delta"] is None

    # Sorted by |delta| (unique-op rows last, by their own cycle count): the
    # biggest magnitude change comes first.
    assert rows[0]["op"] == "/conv1/Conv"
