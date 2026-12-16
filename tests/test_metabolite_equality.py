import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem

from fiora.MOL.FragmentationTree import Fragment
from fiora.MOL.Metabolite import Metabolite
from fiora.MOL.MetaboliteIndex import MetaboliteIndex

# Equivalent atom orderings whose computed masses differ by floating-point rounding.
PHOSPHATE_SMILES = 'O=P(O)(O)OCC(O)CO'
REORDERED_PHOSPHATE_SMILES = 'C(OP(O)(=O)O)C(CO)O'


@pytest.fixture(params=['metabolite', 'fragment'])
def make_entity(request):
    if request.param == 'metabolite':
        return Metabolite
    return lambda smiles: Fragment(Chem.MolFromSmiles(smiles))


def test_equivalent_atom_orderings_compare_equal(make_entity):
    original = make_entity(PHOSPHATE_SMILES)
    reordered = make_entity(REORDERED_PHOSPHATE_SMILES)

    assert original == reordered
    assert reordered == original


def test_different_masses_with_identical_fingerprints_compare_unequal(make_entity):
    heptane = make_entity('CCCCCCC')
    octane = make_entity('CCCCCCCC')

    assert heptane.get_morganFinger() == octane.get_morganFinger()
    assert heptane != octane
    assert octane != heptane


@pytest.mark.parametrize(
    ('left', 'right'),
    [('CCCO', 'CC(O)C'), ('CCO', '[13CH3]CO'), ('N', '[NH4+]')],
    ids=['isomers', 'isotopes', 'charge'],
)
def test_different_structures_compare_unequal(make_entity, left, right):
    assert make_entity(left) != make_entity(right)


def test_metabolite_index_merges_equivalent_atom_orderings():
    metabolites = [
        Metabolite(PHOSPHATE_SMILES),
        Metabolite(REORDERED_PHOSPHATE_SMILES),
        Metabolite('CCCCCCC'),
        Metabolite('CCCCCCCC'),
    ]
    index = MetaboliteIndex()
    index.index_metabolites(metabolites)

    assert [m.get_id() for m in metabolites] == [0, 0, 1, 2]
    assert index.get_number_of_metabolites() == 3


@pytest.fixture(scope='module')
def preprocess_module():
    path = (
        Path(__file__).resolve().parents[1]
        / 'resources/data/msnlib/preprocess_msnlib.py'
    )
    spec = importlib.util.spec_from_file_location('msnlib_preprocess', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('split', ['training', 'validation', 'test'])
def test_reference_splits_match_reordered_structures(
    preprocess_module, tmp_path, split
):
    reference = pd.DataFrame(
        [{'dataset': split, 'group_id': 99, 'SMILES': PHOSPHATE_SMILES}]
    )
    path = tmp_path / 'reference.csv'
    reference.to_csv(path)
    df = pd.DataFrame(
        {
            'group_id': range(20),
            'Metabolite': [Metabolite(REORDERED_PHOSPHATE_SMILES)]
            + [Metabolite('C' * n) for n in range(1, 20)],
        }
    )

    result = preprocess_module._assign_reference_splits(
        df, str(path), None, None, None, seed=42
    )

    assert result.loc[result['group_id'] == 0, 'datasplit'].item() == split


@pytest.mark.parametrize('split', ['train', 'val', 'test'])
def test_notebook_reference_splits_match_reordered_structures(split):
    notebook_path = (
        Path(__file__).resolve().parents[1] / 'lib_loader/msnlib_loader.ipynb'
    )
    notebook = json.loads(notebook_path.read_text())
    other_dfs = {
        key: pd.DataFrame({'SMILES': [PHOSPHATE_SMILES] if key == split else []})
        for key in ['train', 'val', 'test']
    }
    namespace = {
        'Metabolite': Metabolite,
        'other_dfs': other_dfs,
        'df': pd.DataFrame(
            {'group_id': [0], 'Metabolite': [Metabolite(REORDERED_PHOSPHATE_SMILES)]}
        ),
    }
    sources = [''.join(cell.get('source', [])) for cell in notebook['cells']]
    lookup_source = next(s for s in sources if s.startswith('lookup_table ='))
    assignment_source = next(s for s in sources if s.startswith('train, val, test ='))
    exec(lookup_source, namespace)
    exec(assignment_source, namespace)

    assert namespace[split] == [0]
    assert all(not namespace[key] for key in other_dfs if key != split)
