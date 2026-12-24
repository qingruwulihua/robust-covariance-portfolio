import numpy as np
import pytest

from robust_covariance.data import make_synthetic_returns, parse_ff49_text

HEADER = "," + ",".join(f"Ind{i:02d}" for i in range(49))


def _row(date, values):
    return date + "," + ",".join(str(v) for v in values)


def test_parse_value_weighted_section_and_missing_codes():
    text = "\n".join(
        [
            "This file was created using the 202610 CRSP database.",
            "Missing data are indicated by -99.99 or -999.",
            "",
            "  Average Value Weighted Returns -- Daily",
            HEADER,
            _row("20200102", [1.00, -99.99, -999] + [0.50] * 46),
            _row("20200103", [2.00] + [0.25] * 48),
            "",
            "  Average Equal Weighted Returns -- Daily",
            HEADER,
            _row("20200102", [9.99] * 49),
        ]
    )
    frame = parse_ff49_text(text)
    assert frame.shape == (2, 49)
    # Percent -> decimal conversion.
    assert frame.iloc[0, 0] == pytest.approx(0.01)
    assert frame.iloc[1, 0] == pytest.approx(0.02)
    # Missing codes become NaN.
    assert np.isnan(frame.iloc[0, 1])
    assert np.isnan(frame.iloc[0, 2])
    # Equal-weighted section must not leak in.
    assert frame.max().max() < 0.09


def test_parse_rejects_missing_section():
    with pytest.raises(ValueError):
        parse_ff49_text("no sections here\n20200102,1.0")


def test_synthetic_returns_are_deterministic_and_labelled():
    a = make_synthetic_returns(n_days=50, seed=7)
    b = make_synthetic_returns(n_days=50, seed=7)
    assert a.equals(b)
    assert all(c.startswith("SYN") for c in a.columns)
