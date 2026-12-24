import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch_geometric.data import Batch

from fiora.cli.predict import build_metabolites
from fiora.GNN.FioraModel import FioraModel
from fiora.GNN.Losses import GraphwiseKLLoss
from fiora.MOL.ionization import IonReference, parse_ion
from fiora.MOL.Metabolite import Metabolite
from fiora.MOL.MetaboliteIndex import MetaboliteIndex
from fiora.MS.SimulationFramework import SimulationFramework
from fiora.MS.spectral_scores import spectral_cosine


@pytest.mark.parametrize(
    ('mode', 'expected'),
    [
        ('[M]+', 81.97191634409),
        ('[M]-', 81.97301350391),
        ('[M-H]-', 80.96518847191),
        ('[M-2H]-', 79.95736343991),
        ('[M+H]+', 82.97974137609),
    ],
)
def test_sulfur_fragment(mode, expected):
    ion = IonReference.from_mol(Chem.MolFromSmiles('O=[SH](=O)O'))
    assert ion.mz(mode) == pytest.approx(expected, abs=1e-8)
    assert ion.mask() == (True, True, True, True, False)
    assert not ion.allows('[M-3H]-')


@pytest.mark.parametrize(('smiles', 'mode'), [('[Cl-]', '[M]-'), ('[NH4+]', '[M]+')])
def test_existing_formal_charge_not_counted_twice(smiles, mode):
    mol = Chem.MolFromSmiles(smiles)
    assert IonReference.from_mol(mol).mz(mode) == Descriptors.ExactMolWt(mol)


def test_isotopes_do_not_count_as_removable_protium():
    water = Chem.MolFromSmiles('[2H]O')
    for mol in [water, Chem.AddHs(water)]:
        ion = IonReference.from_mol(mol)
        assert ion.hydrogens == 1
        assert not ion.allows('[M-2H]-')
    with pytest.raises(ValueError, match='Unsupported'):
        parse_ion('[M+2H]2+')


def methanol():
    mol = Metabolite('CO')
    mol.create_molecular_structure_graph()
    mol.compute_graph_attributes()
    mol.fragment_MOL()
    return mol


def test_matching_respects_polarity_and_channel_order_on_shared_tree():
    mol = methanol()
    for mode, mass in [('[M-H]-', 17.00328823191), ('[M]+', 17.00219107209)]:
        mol.match_fragments_to_peaks(
            [mass, 99.0], [1.0, 0.1], ionization='masked', precursor_mode=mode
        )
        label, matched = mol.peak_matches[mass]['ion_modes'][0]
        assert label == '[M-H]' + mode[-1]
        assert matched == pytest.approx(mass, abs=1e-8)
        assert mol.edge_count_matrix.nonzero().tolist() == [[0, 7], [1, 2]]
        assert (~mol.edge_ion_mask).nonzero().tolist() == [[0, 9], [1, 4]]


@pytest.mark.parametrize(('first', 'second'), [('CCO', 'OCC'), ('OCC', 'CCO')])
@pytest.mark.parametrize('policy', ['recompute', 'ignore'])
def test_cached_tree_respects_atom_order(first, second, policy):
    def graph(smiles):
        mol = Metabolite(smiles)
        mol.create_molecular_structure_graph()
        mol.compute_graph_attributes()
        return mol

    original, duplicate, reordered = molecules = [
        graph(s) for s in (first, first, second)
    ]
    index = MetaboliteIndex()
    index.index_metabolites(molecules)
    index.create_fragmentation_trees()
    index.add_fragmentation_trees_to_metabolite_list(molecules, policy)
    assert original.get_id() == reordered.get_id()
    assert original.edges_as_tuples == reordered.edges_as_tuples
    assert duplicate.fragmentation_tree is original.fragmentation_tree
    assert reordered.fragmentation_tree is not original.fragmentation_tree

    fresh = graph(second)
    fresh.fragment_MOL()
    for mol in (reordered, fresh):
        mol.match_fragments_to_peaks(
            [17.00328823191], [1.0], ionization='masked', precursor_mode='[M-H]-'
        )
    assert fresh.edge_count_matrix.sum() > 0
    torch.testing.assert_close(reordered.edge_count_matrix, fresh.edge_count_matrix)
    torch.testing.assert_close(reordered.edge_ion_mask, fresh.edge_ion_mask)


def test_impossible_hydrogen_loss_removed_from_matching_and_export():
    mol = methanol()
    # Cleaving CO produces a water reference on the right, with only two H.
    mass = 14.98763816791
    mol.probs = torch.zeros(22)
    mol.probs[7], mol.probs[9], mol.probs[-1] = 0.4, 0.35, 0.25
    sim = SimulationFramework()
    for policy in ('charge', 'filtered', 'masked'):
        mol.match_fragments_to_peaks(
            [mass], [1.0], ionization=policy, precursor_mode='[M-H]-'
        )
        assert bool(mol.peak_matches) == (policy == 'charge')
        assert torch.isfinite(mol.compiled_probsALL).all()
        peaks = sim.simulate_spectrum(
            mol, 'probs', precursor_mode='[M-H]-', ionization=policy
        )
        assert ('O//[M-3H]-' in peaks['annotation']) == (policy == 'charge')
        assert peaks['intensity'][
            peaks['annotation'].index('O//[M-H]-')
        ] == pytest.approx(0.4)


def test_export_filter_preserves_square_root_model_intensities():
    mol = methanol()
    mol.probs = torch.zeros(22)
    mol.probs[7], mol.probs[9], mol.probs[-1] = 0.3, 0.6, 0.1
    peaks = SimulationFramework().simulate_spectrum(
        mol,
        'probs',
        precursor_mode='[M-H]-',
        ionization='filtered',
        transform_prob='square',
    )
    assert peaks['annotation'] == ['CO//[M-H]-', 'O//[M-H]-']
    assert peaks['intensity'] == pytest.approx([(0.1 / 0.6) ** 2, (0.3 / 0.6) ** 2])


def test_precursor_matches_requested_ion_only():
    mol = methanol()
    mol.match_fragments_to_peaks(
        [31.01893829591, 33.03458835991],
        [1.0, 1.0],
        ionization='masked',
        precursor_mode='[M-H]-',
    )
    assert list(mol.peak_matches) == [31.01893829591]
    assert mol.precursor_count.item() == 1


@pytest.mark.parametrize('policy', ['charge', 'filtered', 'masked'])
def test_recursive_trees_cannot_relabel_fragments_as_precursors(policy):
    mol = methanol()
    mol.fragment_MOL(depth=2)
    with pytest.raises(ValueError, match='fragmentation-depth 1'):
        mol.match_fragments_to_peaks(
            [17.00328823191], [1.0], ionization=policy, precursor_mode='[M-H]-'
        )
    with pytest.raises(ValueError, match='fragmentation-depth 1'):
        SimulationFramework().simulate_spectrum(mol, 'probs', ionization=policy)


def test_precursor_removal_includes_first_bin_and_scores_empty_spectra():
    measured = {'mz': [100.0, 120.0], 'intensity': [0.8, 0.2]}
    predicted = {'mz': [100.0, 150.0], 'intensity': [0.8, 0.2]}
    assert spectral_cosine(measured, predicted, remove_mz=100.0) == 0
    precursor_only = {'mz': [120.0], 'intensity': [1.0]}
    assert spectral_cosine(
        measured, precursor_only, remove_mz=120.0, with_bias=True
    ) == (0.0, 1.0)


@pytest.fixture
def small_model():
    params = json.loads(
        (
            Path(__file__).parents[1]
            / 'fiora/resources/models/fiora_OS_v1.0.0_params.json'
        ).read_text()
    )
    params.update(
        ionization='masked',
        depth=1,
        embedding_dimension=12,
        hidden_dimension=12,
        dense_dim=8,
    )
    return FioraModel(params)


@pytest.mark.parametrize('policy', ['legacy', 'masked'])
def test_predictions_do_not_depend_on_preceding_graph(small_model, policy):
    model = small_model.eval()
    model.model_params['ionization'] = policy
    frame = pd.DataFrame(
        {
            'Name': ['benzene', 'ethanol'],
            'SMILES': ['c1ccccc1', 'CCO'],
            'Precursor_type': ['[M-H]-'] * 2,
            'CE': [35.0] * 2,
            'Instrument_type': ['HCD'] * 2,
        }
    )
    frame, _ = build_metabolites(frame, model.model_params)
    graphs = [
        mol.as_geometric_data(with_labels=False, masked=policy == 'masked')
        for mol in frame.Metabolite
    ]
    with torch.no_grad():
        together = model(Batch.from_data_list(graphs))
        for i, graph in enumerate(graphs):
            alone = model(Batch.from_data_list([graph]))
            start, end = together['segment_ptr'][i : i + 2].tolist()
            torch.testing.assert_close(
                together['fragment_probs'][start:end], alone['fragment_probs']
            )


def test_masked_batch_and_checkpoint(tmp_path, small_model):
    model = small_model
    params = model.model_params
    frame = pd.DataFrame(
        {
            'Name': ['water loss', 'ring'],
            'SMILES': ['CO', 'c1ccccc1'],
            'Precursor_type': ['[M-H]-', '[M]+'],
            'CE': [20.0, 30.0],
            'Instrument_type': ['HCD', 'HCD'],
        }
    )
    frame, rejected = build_metabolites(frame, params)
    assert rejected.empty
    graphs = []
    for mol in frame.Metabolite:
        mass = mol.get_theoretical_precursor_mz(ionization='masked')
        mol.match_fragments_to_peaks([mass], [1.0], ionization='masked')
        graphs.append(mol.as_geometric_data())
    batch = Batch.from_data_list(graphs)
    result = model(batch)
    probs = result['fragment_probs']
    assert torch.all(probs[~batch.compiled_validation_maskALL] == 0)
    assert torch.all(batch.compiled_probsALL[~batch.compiled_validation_maskALL] == 0)
    _, middle, end = result['segment_ptr'].tolist()
    assert probs[:middle].sum().item() == pytest.approx(2)
    assert probs[middle : end - 2].count_nonzero() == 0
    assert probs[-2:].tolist() == [1, 1]
    loss = GraphwiseKLLoss()(probs, batch.compiled_probsALL, result['segment_ptr'])
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    path = str(tmp_path / 'model.pt')
    model.eval()
    model.save(path)
    restored = FioraModel.load_from_state_dict(path).eval()
    assert restored.model_params['ionization'] == 'masked'
    torch.testing.assert_close(
        restored(batch)['fragment_probs'], model(batch)['fragment_probs']
    )
    del batch.edge_ion_mask
    with pytest.raises(ValueError, match='edge_ion_mask'):
        restored(batch)
