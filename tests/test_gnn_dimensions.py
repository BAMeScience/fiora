import pytest
import torch

from fiora.GNN.FeatureEmbedding import FeatureEmbedding
from fiora.GNN.GNN import GNN


@pytest.mark.parametrize(
    ('depth', 'stack', 'expected'), [(0, True, 15), (2, False, 16), (2, True, 47)]
)
def test_gnn_width_matches_actual_node_embeddings(depth, stack, expected):
    with pytest.warns(UserWarning, match='Reducing dimension from 16 to 15'):
        embedding = FeatureEmbedding({'a': 2, 'b': 3, 'c': 4}, 16, 'concat')
    gnn = GNN(
        hidden_features=16,
        depth=depth,
        embedding_dim=embedding.get_embedding_dimension(),
        layer_stacking=stack,
    )
    batch = {
        'node_embedding': embedding(torch.zeros((2, 3), dtype=torch.long)),
        'edge_index': torch.tensor([[0, 1], [1, 0]]),
        'edge_type': torch.tensor([0, 0]),
    }
    assert gnn.get_embedding_dimension() == expected
    assert gnn(batch).shape == (2, expected)


def test_incompatible_residual_widths_fail_at_construction():
    with pytest.raises(ValueError, match='Residual connections.*15.*16'):
        GNN(hidden_features=16, depth=2, embedding_dim=15, residual_connections=True)


def test_concat_requires_at_least_one_channel_per_feature():
    with pytest.raises(ValueError, match='Embedding dimension must be at least 3'):
        FeatureEmbedding({'a': 2, 'b': 3, 'c': 4}, 2, 'concat')
