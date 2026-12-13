"""D5.9 — unit tests for F-03 / F-04 (API/lock/eval cases live in existing suites)."""

from __future__ import annotations

import os

import pytest

from src.external_fraud.analytics import sanitize_csv_text_cell
from src.external_fraud.exceptions import InvalidTransactionError
from src.external_fraud.file_lock import process_is_alive
from src.external_fraud.schemas import validate_raw_transaction
from tests.test_external_fraud_api import synthetic_external_payload


def test_f03_invalid_amt_does_not_echo_cell():
    tx = synthetic_external_payload()
    secret = "LEAK_AMT_VALUE_9e8f7"
    tx["amt"] = secret
    with pytest.raises(InvalidTransactionError) as excinfo:
        validate_raw_transaction(tx)
    assert secret not in str(excinfo.value)
    assert secret not in repr(excinfo.value)
    assert excinfo.value.field == "amt"


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@"])
def test_f04_formula_prefixes_are_quoted(prefix):
    raw = f"{prefix}HYPERLINK(\"http://evil\")"
    assert sanitize_csv_text_cell(raw) == f"'{raw}"


def test_f04_normal_text_untouched():
    assert sanitize_csv_text_cell("fraud_Rippin, Kub and Mann") == "fraud_Rippin, Kub and Mann"
    assert sanitize_csv_text_cell("grocery_pos") == "grocery_pos"
    assert sanitize_csv_text_cell("") == ""
    assert sanitize_csv_text_cell(None) == ""
    assert sanitize_csv_text_cell("12.50") == "12.50"


def test_f01_current_process_is_alive():
    assert process_is_alive(os.getpid()) is True
    assert process_is_alive(0) is False
