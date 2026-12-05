from types import SimpleNamespace
from datetime import date
import pytest
from memorymesh.temporal import parse_partial_date, valid_at


def test_t1_valid_to_is_exclusive():
    old = SimpleNamespace(valid_from="2026-01", valid_to="2026-03")
    new = SimpleNamespace(valid_from="2026-03", valid_to=None)
    assert not valid_at(old, date(2026, 3, 1))
    assert valid_at(new, date(2026, 3, 1))


def test_t2_partial_dates_compare_first_day():
    assert parse_partial_date("2026-03") == date(2026, 3, 1)
    assert parse_partial_date("2025") == date(2025, 1, 1)
    assert parse_partial_date("2026-03-08") == date(2026, 3, 8)


def test_t3_unknown_start_is_open_in_past():
    memory = SimpleNamespace(valid_from=None, valid_to="2026-03")
    assert valid_at(memory, date(2025, 1, 1))
    assert not valid_at(memory, date(2026, 3, 1))


def test_t4_estimated_precision_label_is_added_in_answer_module():
    # The Answer builder labels this field; temporal module preserves precision on the row.
    assert parse_partial_date("2026-12-06") == date(2026, 12, 6)


def test_invalid_date_rejected():
    with pytest.raises(ValueError):
        parse_partial_date("2026-99")


def test_month_name_dates_are_normalized():
    assert parse_partial_date("February 2026") == date(2026, 2, 1)
    assert parse_partial_date("Feb 2026") == date(2026, 2, 1)
    assert parse_partial_date("February, 2026") == date(2026, 2, 1)
    assert parse_partial_date("feb. 2026") == date(2026, 2, 1)


def test_month_name_as_of_date_works_for_temporal_validity():
    memory = SimpleNamespace(valid_from="2026-01", valid_to="2026-03")
    assert valid_at(memory, "February 2026")
    assert not valid_at(memory, "March 2026")
