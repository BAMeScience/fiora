import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from fiora.cli import eval as evaluation
from fiora.cli import train
from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
from fiora.GNN.fabric_training import run_epoch
from fiora.GNN.Losses import GraphwiseKLLoss, GraphwiseKLLossMetric
from fiora.MOL.Metabolite import Metabolite


@pytest.fixture
def library():
    return pd.DataFrame(
        {
            'SMILES': ['CO', 'CCO', 'CC'],
            'group_id': [10, 20, 30],
            'datasplit': ['training', 'validation', 'test'],
            'CE': [30.0] * 3,
            'Instrument_type': ['HCD'] * 3,
            'Precursor_type': ['[M-H]-'] * 3,
            'peaks': [
                json.dumps({'mz': [17.003288, 31.018938], 'intensity': [1.0, 2.0]}),
                json.dumps({'mz': [17.003288, 45.034588], 'intensity': [1.0, 2.0]}),
                'not a spectrum',
            ],
            'ppm_peak_tolerance': [1e-5, 1e-5, -1.0],
        }
    )


def training_args(monkeypatch, tmp_path, library, *extra):
    path = tmp_path / 'library.csv'
    library.to_csv(path)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'fiora-train',
            '-i',
            str(path),
            '-o',
            str(tmp_path / 'model.pt'),
            '--device',
            'cpu',
            *extra,
        ],
    )
    return train.parse_args()


def test_held_out_rows_excluded_before_tolerance_validation(
    monkeypatch, tmp_path, library
):
    args = training_args(monkeypatch, tmp_path, library)
    assert train._read_training_csv(args).group_id.tolist() == [10, 20]
    library.loc[1, 'group_id'] = 10
    args = training_args(monkeypatch, tmp_path, library)
    with pytest.raises(ValueError, match='both training and validation'):
        train._read_training_csv(args)


@pytest.mark.parametrize('which', ['training', 'validation'])
def test_filtered_split_never_reassigned(monkeypatch, tmp_path, library, which):
    library.loc[library.datasplit == which, 'peaks'] = '{"mz":[1000],"intensity":[1]}'
    training_args(monkeypatch, tmp_path, library, '--ionization', 'masked')
    with pytest.raises(ValueError, match=f'No {which} spectra'):
        train.main()


def test_explicit_split_without_groups_and_training_only():
    assert train._split_geo_data(
        [1, 2], False, 0.8, 42, split_labels=['validation', 'training']
    ) == ([2], [1])
    assert train._split_geo_data(
        [1, 2], True, 0.8, 42, split_labels=['training'] * 2
    ) == ([1, 2], [])


@pytest.mark.parametrize('cache', ['--use-frag-index', '--no-use-frag-index'])
def test_random_split_keeps_named_groups_together(
    monkeypatch, tmp_path, library, cache
):
    rows = pd.concat([library.iloc[:2]] * 2, ignore_index=True).drop(
        columns='datasplit'
    )
    rows['group_id'] = ['scaffold-a', 'scaffold-a', 'scaffold-b', 'scaffold-b']
    training_args(
        monkeypatch,
        tmp_path,
        rows,
        cache,
        '--ionization',
        'masked',
        '--hidden-dimension',
        '12',
        '--embedding-dimension',
        '12',
        '--dense-dim',
        '8',
    )

    def check_split(**kw):
        train_ids = {d.group_id for d in kw['train_data']}
        val_ids = {d.group_id for d in kw['val_data']}
        assert train_ids | val_ids == {'scaffold-a', 'scaffold-b'}
        assert train_ids.isdisjoint(val_ids)
        assert len(kw['train_data']) == len(kw['val_data']) == 2
        return {'file': 'unused'}, {}

    monkeypatch.setattr(train, 'train_fabric_loop', check_split)
    train.main()


def test_missing_group_is_not_replaced_by_cache_id(monkeypatch, tmp_path, library):
    library['group_id'] = ['group-a', None, 'group-b']
    args = training_args(monkeypatch, tmp_path, library)
    with pytest.raises(ValueError, match='Missing group identifiers'):
        train._read_training_csv(args)


def test_precursor_categories_do_not_overlap_instruments(
    monkeypatch, tmp_path, library
):
    args = training_args(monkeypatch, tmp_path, library)
    params = {'setup_features': ['precursor_mode', 'instrument']}
    setup = train._training_encoders(args, params)[2]
    for i, mode in enumerate(['[M+H]+', '[M-H]-', '[M]+', '[M]-']):
        encoded = setup.encode(1, {'precursor_mode': mode, 'instrument': 'Q-TOF'})
        assert encoded[0].nonzero().flatten().tolist() == [i, 5]
    legacy = CovariateFeatureEncoder(params['setup_features'])
    with pytest.raises(ValueError, match='Unsupported precursor_mode'):
        legacy.encode(1, {'precursor_mode': '[M]+', 'instrument': 'HCD'})
    other = legacy.encode(1, {'precursor_mode': '[M-H]-', 'instrument': 'unknown'})
    assert other[0].nonzero().flatten().tolist() == [1, legacy.encoding_dim - 1]


def test_unsupported_precursor_is_not_silently_dropped(monkeypatch, tmp_path, library):
    library.loc[0, 'Precursor_type'] = '[M+2H]+'
    training_args(monkeypatch, tmp_path, library)
    with pytest.raises(ValueError, match='Unsupported precursor_mode'):
        train.main()
    with pytest.raises(ValueError, match='Unsupported precursor_mode'):
        evaluation._prepare_metabolites(
            library, SimpleNamespace(model_params={}), False
        )


@pytest.mark.parametrize(
    'peaks',
    [
        'not a spectrum',
        '{"mz":[17,31],"intensity":[1]}',
        '{"mz":[17,31],"intensity":[-1,2]}',
        '{"mz":[17],"intensity":[NaN]}',
    ],
)
def test_eval_rejects_malformed_selected_spectra(monkeypatch, tmp_path, library, peaks):
    path = tmp_path / 'eval.csv'
    library.loc[1, 'peaks'] = peaks
    library.rename(columns={'peaks': 'observed'}).to_csv(path)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'fiora-eval',
            '-i',
            str(path),
            '-m',
            'unused.pt',
            '--splits',
            'validation',
            '--peaks-col',
            'observed',
        ],
    )
    with pytest.raises(ValueError, match='Invalid peaks in 1 selected'):
        evaluation.main()


def test_eval_rejects_incomplete_scores():
    with pytest.raises(ValueError, match='missing or non-finite'):
        evaluation._metric_stats(pd.DataFrame({'cosine': [0.8, None]}), 'cosine')


@pytest.mark.parametrize(
    'peaks',
    [
        None,
        {'mz': 17.0, 'intensity': 1.0},
        {'mz': [17.0, 31.0], 'intensity': [1.0]},
        {'mz': [17.0, 31.0], 'intensity': [0.0, 0.0]},
        {'mz': [17.0, 31.0], 'intensity': [-1.0, 2.0]},
        {'mz': [float('nan')], 'intensity': [1.0]},
        {'mz': [17.0], 'intensity': [float('inf')]},
        {'mz': [17.0, 99.0], 'intensity': [0.0, 1.0]},
    ],
)
def test_unusable_spectrum_is_skipped(peaks):
    mol = Metabolite('CO')
    mol.create_molecular_structure_graph()
    mol.compute_graph_attributes()
    mol.fragment_MOL()
    mol.metadata = {'precursor_mode': '[M-H]-'}
    assert train._match_peaks_task((7, mol, peaks, 1e-5, 'masked')) == (7, False)


def test_resume_restores_encoders_and_target(monkeypatch, tmp_path, library):
    def fake_loop(**kw):
        model = kw['model']
        assert kw['y_label'] == 'compiled_probsSQRT'
        assert model.model_params['ionization'] == 'masked'
        assert len(kw['train_data']) == len(kw['val_data']) == 1
        data = kw['train_data'][0]
        assert (
            data.static_graph_features.shape[1]
            == model.model_params['static_feature_dimension']
        )
        assert data.static_graph_features[0, 0] == pytest.approx(0.5)
        assert data.static_graph_features[0, 1] == pytest.approx(32.026215 / 500)
        if not checkpoint.exists():
            model.save(str(checkpoint))
        return {'file': str(checkpoint)}, {}

    checkpoint = tmp_path / 'model.pt'
    monkeypatch.setattr(train, 'train_fabric_loop', fake_loop)
    training_args(
        monkeypatch,
        tmp_path,
        library,
        '--instruments',
        'HCD',
        '--precursor-modes',
        '[M+H]+,[M-H]-,[M]+,[M]-',
        '--ce-upper-limit',
        '60',
        '--weight-upper-limit',
        '500',
        '--ionization',
        'masked',
        '--y-label',
        'compiled_probsSQRT',
        '--hidden-dimension',
        '12',
        '--embedding-dimension',
        '12',
        '--dense-dim',
        '8',
    )
    train.main()
    training_args(monkeypatch, tmp_path, library, '--resume', str(checkpoint))
    train.main()
    training_args(
        monkeypatch,
        tmp_path,
        library,
        '--resume',
        str(checkpoint),
        '--precursor-modes',
        '[M-H]-,[M+H]+,[M]+,[M]-',
    )
    with pytest.raises(ValueError, match='categories differ'):
        train.main()


@pytest.mark.parametrize(
    'mask_name', ['validation_mask', 'compiled_validation_maskALL']
)
def test_validation_mask_keeps_kl_graph_boundaries(mask_name):
    pred = torch.tensor([0.1, 0.2, 0.7, 0.4, 0.1, 0.2, 0.3])
    target = torch.tensor([0.0, 0.3, 0.7, 0.3, 0.0, 0.0, 0.7])
    keep = torch.tensor([False, True, True, True, False, False, True])
    batch = Data(
        y=target,
        weight_tensor=torch.ones_like(target),
        validation_mask=torch.ones(2, 1, dtype=torch.bool),
        compiled_validation_maskALL=keep,
    )

    class Predictor(torch.nn.Module):
        def forward(self, batch, **kwargs):
            return {'fragment_probs': pred, 'segment_ptr': torch.tensor([0, 3, 7])}

    loss_fn = GraphwiseKLLoss()
    expected = loss_fn(pred[keep], target[keep], torch.tensor([0, 2, 4])).item()
    loss, _, metric = run_epoch(
        fabric=SimpleNamespace(device='cpu'),
        model=Predictor(),
        dataloader=[batch],
        loss_fn=loss_fn,
        metric=GraphwiseKLLossMetric(),
        metric_name='kl',
        y_tag='y',
        with_weights=False,
        with_rt=False,
        with_ccs=False,
        rt_metric=False,
        use_validation_mask=True,
        mask_name=mask_name,
    )
    assert loss == pytest.approx(expected)
    assert metric == pytest.approx(expected)
