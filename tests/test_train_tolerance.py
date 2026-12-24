import sys

import pytest

from fiora.cli import train
from fiora.cli.train import _check_tolerance, _resolve_tolerance
from fiora.MOL.constants import DEFAULT_PPM
from fiora.MS.ms_utility import do_mz_values_match

COL = 'ppm_peak_tolerance'


def test_relative_tolerance_from_column_is_used():
    assert _resolve_tolerance({COL: 2e-5}, COL, DEFAULT_PPM) == 2e-5


def test_missing_column_uses_default():
    assert _resolve_tolerance({}, COL, DEFAULT_PPM) == DEFAULT_PPM


@pytest.mark.parametrize('value', [None, float('nan'), 'not a number'])
def test_empty_or_invalid_value_uses_default(value):
    assert _resolve_tolerance({COL: value}, COL, DEFAULT_PPM) == DEFAULT_PPM


@pytest.mark.parametrize('value', [20.0, 10, 0.05, 0.01])
def test_tolerance_given_in_ppm_is_rejected(value):
    with pytest.raises(ValueError, match='not ppm'):
        _resolve_tolerance({COL: value}, COL, DEFAULT_PPM)


def test_default_tolerance_is_checked():
    assert _check_tolerance(DEFAULT_PPM, '--ppm') == DEFAULT_PPM
    with pytest.raises(ValueError, match='--ppm'):
        _check_tolerance(20.0, '--ppm')


@pytest.mark.parametrize('value', ['nan', 'inf', '-inf', '-1', '20'])
def test_invalid_cli_tolerance_fails_before_csv_read(monkeypatch, value):
    monkeypatch.setattr(
        sys, 'argv', ['fiora-train', '-i', 'unused.csv', f'--ppm={value}']
    )
    with pytest.raises(ValueError, match='--ppm'):
        train.main()


@pytest.mark.parametrize('value', ['NaN', 'inf', '-inf', '-1e-5', '20'])
def test_invalid_csv_tolerance_fails_before_graphs(tmp_path, monkeypatch, value):
    path = tmp_path / 'spectra.csv'
    path.write_text(f'id,tol\n10,1e-5\n42,{value}\n')
    monkeypatch.setattr(
        sys, 'argv', ['fiora-train', '-i', str(path), '--ppm-col', 'tol']
    )
    with pytest.raises(ValueError, match="CSV row index 42: 'tol'"):
        train.main()


def test_csv_defaults_and_row_limit(tmp_path, monkeypatch):
    path = tmp_path / 'spectra.csv'
    path.write_text(f'id,{COL}\n1,\n2,1e-5\n3,0\n4,20\n')
    monkeypatch.setattr(
        sys,
        'argv',
        ['fiora-train', '-i', str(path), '--ppm', '2e-5', '--max-rows', '3'],
    )
    args = train.parse_args()
    assert train._read_training_csv(args)[COL].tolist() == [2e-5, 1e-5, 0.0]
    path.write_text('id,SMILES\n1,CCO\n')
    assert train._read_training_csv(args)[COL].tolist() == [2e-5]


def test_matching_uses_absolute_floor_only_when_needed():
    assert do_mz_values_match(200, 200.009, tolerance=1e-5)
    assert not do_mz_values_match(200, 200.011, tolerance=1e-5)
    assert do_mz_values_match(200, 200.009, tolerance=0)
    assert do_mz_values_match(200, 200.019, tolerance=1e-4)
