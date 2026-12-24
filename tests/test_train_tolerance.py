import pytest

from fiora.cli.train import _check_tolerance, _resolve_tolerance
from fiora.MOL.constants import DEFAULT_PPM

COL = 'ppm_peak_tolerance'


def test_relative_tolerance_from_column_is_used():
    assert _resolve_tolerance({COL: 2e-5}, COL, DEFAULT_PPM) == 2e-5


def test_missing_column_uses_default():
    assert _resolve_tolerance({}, COL, DEFAULT_PPM) == DEFAULT_PPM


@pytest.mark.parametrize('value', [None, float('nan'), 'not a number'])
def test_empty_or_invalid_value_uses_default(value):
    assert _resolve_tolerance({COL: value}, COL, DEFAULT_PPM) == DEFAULT_PPM


@pytest.mark.parametrize('value', [20.0, 10, 0.05])
def test_tolerance_given_in_ppm_is_rejected(value):
    with pytest.raises(ValueError, match='not ppm'):
        _resolve_tolerance({COL: value}, COL, DEFAULT_PPM)


def test_default_tolerance_is_checked():
    assert _check_tolerance(DEFAULT_PPM, '--ppm') == DEFAULT_PPM
    with pytest.raises(ValueError, match='--ppm'):
        _check_tolerance(20.0, '--ppm')
