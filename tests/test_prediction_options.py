import sys
from pathlib import Path

import pandas as pd
import pytest

from fiora.cli import predict
from fiora.GNN.CovariateFeatureEncoder import UnsupportedCategoryError
from fiora.MS.ms_utility import merge_duplicate_peaks

EXAMPLES = Path(__file__).parents[1] / 'examples/example_input.csv'
DISCONNECTED = 'C1=CC(=C(C=C1[N+](=O)[O-])Cl)NC(=O)C2=C(C=CC(=C2)Cl)O.C(CO)N'


def run_prediction(monkeypatch, source, output, *options):
    monkeypatch.setattr(
        sys, 'argv', ['fiora-predict', '-i', str(source), '-o', str(output), *options]
    )
    predict.main()


def test_rejected_structures_do_not_abort_prediction(tmp_path, monkeypatch, capsys):
    rows = pd.read_csv(EXAMPLES, nrows=6)
    rows['SMILES'] = ['CCO', DISCONNECTED, 'bad', None, '[Na+]', 'CO']
    source, output, errors = (tmp_path / f for f in ('input.csv', 'out.mgf', 'bad.csv'))
    rows.to_csv(source, index=False)
    run_prediction(
        monkeypatch, source, output, '--error-smiles', str(errors), '--progress'
    )
    messages = capsys.readouterr()
    assert 'Skipped 4' in messages.out
    assert 'Prepare molecules' in messages.err and 'Predict spectra' in messages.err
    titles = [s for s in output.read_text().splitlines() if s.startswith('TITLE=')]
    assert titles == ['TITLE=Example_0', 'TITLE=Example_5']
    rejected = pd.read_csv(errors)
    pd.testing.assert_frame_equal(
        rejected[rows.columns], rows.iloc[1:5].reset_index(drop=True)
    )
    assert rejected.reason.tolist() == [
        'Disconnected structure',
        'Invalid SMILES',
        'Missing SMILES',
        'Structure has no bonds',
    ]


@pytest.mark.parametrize('policy', ['filtered', 'masked'])
def test_impossible_precursor_only_rejects_its_row(tmp_path, monkeypatch, policy):
    source, output, errors = (tmp_path / f for f in ('input.csv', 'out.mgf', 'bad.csv'))
    rows = pd.read_csv(EXAMPLES, nrows=2)
    rows['SMILES'] = ['CCO', 'ClC(Cl)(Cl)Cl']
    rows['Precursor_type'] = '[M-H]-'
    rows.to_csv(source, index=False)
    run_prediction(
        monkeypatch,
        source,
        output,
        '--ionization',
        policy,
        '--error-smiles',
        str(errors),
    )
    titles = [s for s in output.read_text().splitlines() if s.startswith('TITLE=')]
    assert titles == ['TITLE=Example_0']
    rejected = pd.read_csv(errors)
    assert rejected.Name.tolist() == ['Example_1']
    assert rejected.reason.tolist() == ['Insufficient hydrogen for precursor [M-H]-']


@pytest.mark.parametrize('policy', ['legacy', 'charge'])
def test_unfiltered_policies_allow_hydrogen_loss(policy):
    rows = pd.read_csv(EXAMPLES, nrows=1).assign(
        SMILES='ClC(Cl)(Cl)Cl', Precursor_type='[M-H]-'
    )
    prepared, rejected = predict.build_metabolites(rows, {'ionization': policy})
    assert len(prepared) == 1
    assert rejected.empty


def test_rejection_report_preserves_source_fields(tmp_path, monkeypatch, capsys):
    source, output, errors = (tmp_path / f for f in ('input.csv', 'out.mgf', 'bad.csv'))
    source.write_text(
        'Name,SMILES,Precursor_type,CE,Instrument_type,reason,sample_id\n'
        '0001,CCO,[M-H]-,20,HCD,,0045\n'
        '0002,CC.O,[M-H]-,bad,HCD,keep me,0046\n'
        '0003,NA,[M-H]-,21,HCD,NA,0047\n'
    )
    run_prediction(
        monkeypatch, source, output, '--error-smiles', str(errors), '--debug'
    )
    assert 'TITLE=0001\n' in output.read_text()
    original = pd.read_csv(source, dtype=str, keep_default_na=False)
    rejected = pd.read_csv(errors, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(
        rejected[original.columns], original.iloc[1:].reset_index(drop=True)
    )
    assert rejected.fiora_reason.tolist() == [
        'Disconnected structure',
        'Invalid SMILES',
    ]
    assert 'Disconnected structure' in capsys.readouterr().out


def test_invalid_collision_energies_do_not_abort_prediction(tmp_path, monkeypatch):
    source, output, errors = (tmp_path / f for f in ('input.csv', 'out.mgf', 'bad.csv'))
    rows = pd.read_csv(EXAMPLES, nrows=5)
    rows['CE'] = ['bad', '', '20.5', 'NaN', 'inf']
    rows.to_csv(source, index=False)
    run_prediction(monkeypatch, source, output, '--error-smiles', str(errors))
    titles = [s for s in output.read_text().splitlines() if s.startswith('TITLE=')]
    assert titles == ['TITLE=Example_2']
    assert 'COLLISIONENERGY=20.5\n' in output.read_text()
    rejected = pd.read_csv(errors, dtype=str, keep_default_na=False)
    assert rejected.CE.tolist() == ['bad', '', 'NaN', 'inf']
    assert rejected.reason.tolist() == ['Invalid collision energy'] * 4


def test_all_rejected_writes_report_but_preserves_output(tmp_path, monkeypatch):
    source, output, errors = (tmp_path / f for f in ('input.csv', 'out.mgf', 'bad.csv'))
    pd.read_csv(EXAMPLES).iloc[:1].assign(SMILES='CC.[Cl-]').to_csv(source, index=False)
    output.write_text('previous results')
    with pytest.raises(SystemExit, match='No valid molecules'):
        run_prediction(
            monkeypatch, source, output, '--error-smiles', str(errors), '--quiet'
        )
    assert output.read_text() == 'previous results'
    assert pd.read_csv(errors).reason.tolist() == ['Disconnected structure']


@pytest.mark.parametrize('name', ['input.csv', 'out.mgf'])
def test_error_report_cannot_overwrite_input_or_output(tmp_path, monkeypatch, name):
    with pytest.raises(SystemExit) as exc:
        run_prediction(
            monkeypatch,
            tmp_path / 'input.csv',
            tmp_path / 'out.mgf',
            '--error-smiles',
            str(tmp_path / name),
        )
    assert exc.value.code == 2


def test_invalid_precursor_is_not_a_rejected_structure():
    rows = pd.read_csv(EXAMPLES).iloc[:1].assign(Precursor_type='unsupported')
    with pytest.raises(UnsupportedCategoryError):
        predict.build_metabolites(rows, {})


def test_merge_sums_final_intensities_and_keeps_strongest_annotation():
    original = {
        'mz': [100.0, 100.00000000001, 100.0, 100.00001],
        'intensity': [0.2, 0.3, 0.4, 0.1],
        'annotation': ['A//[M]+', 'B//[M]+', 'C//[M]+', 'D//[M]+'],
    }
    merged, alternatives = merge_duplicate_peaks(original)
    assert merged['mz'] == [100.00001, 100.0]
    assert merged['intensity'] == pytest.approx([0.1, 0.9])
    assert merged['annotation'] == ['D//[M]+', 'C//[M]+']
    assert alternatives == [(100.0, 2)]
    assert len(original['mz']) == 4


@pytest.mark.parametrize(
    ('fmt', 'quiet'), [('mgf', '--quiet'), ('msp', '--no-verbose')]
)
def test_example_3_merge_and_quiet_export(tmp_path, monkeypatch, capsys, fmt, quiet):
    source = tmp_path / 'input.csv'
    pd.read_csv(EXAMPLES).query("Name == 'Example_3'").to_csv(source, index=False)
    separate = tmp_path / f'separate.{fmt}'
    merged = tmp_path / f'merged.{fmt}'
    run_prediction(monkeypatch, source, separate, '--annotation')
    messages = capsys.readouterr()
    assert 'Finished prediction' in messages.out
    assert not messages.err
    run_prediction(
        monkeypatch,
        source,
        merged,
        '--merge-peaks',
        '--annotation',
        '--progress',
        '--debug',
        quiet,
    )
    messages = capsys.readouterr()
    assert not messages.out and not messages.err

    def target_peaks(path):
        return [
            s.split() for s in path.read_text().splitlines() if s.startswith('311.938')
        ]

    peaks = target_peaks(separate)
    assert len(peaks) > 1
    [(mass, intensity, label)] = target_peaks(merged)
    assert float(intensity) == pytest.approx(sum(float(p[1]) for p in peaks))
    assert label == max(peaks, key=lambda p: float(p[1]))[2]
    assert f'{mass}: {len(peaks) - 1}' in merged.read_text()
