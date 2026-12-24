"""Reconstruct the feature layout used to train a FIORA checkpoint."""

import math

from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder


def build_feature_encoders(params: dict, *, check_dimensions: bool = True):
    # Older checkpoints label bond features as atom_features. The embedding
    # layouts, in contrast, contain the actual feature names in input order.
    node = AtomFeatureEncoder(
        list(params.get('node_feature_layout', ['symbol', 'num_hydrogen', 'ring_type']))
    )
    bond = BondFeatureEncoder(
        list(params.get('edge_feature_layout', ['bond_type', 'ring_type']))
    )
    defaults = ['molecular_weight', 'precursor_mode', 'instrument']
    if params.get('version_number') != '0.1.0':
        defaults.append('element_composition')
    categories = params.get('setup_features_categorical_set')
    setup = CovariateFeatureEncoder(
        params.get('setup_features', ['collision_energy', *defaults]), categories
    )
    rt = CovariateFeatureEncoder(params.get('rt_features', defaults), categories)
    for encoder, dim_key in (
        (setup, 'static_feature_dimension'),
        (rt, 'static_rt_feature_dimension'),
    ):
        if (
            check_dimensions
            and dim_key in params
            and encoder.encoding_dim != params[dim_key]
        ):
            raise ValueError(
                f'Checkpoint {dim_key}={params[dim_key]} does not match encoder width {encoder.encoding_dim}.'
            )
        for key, feature in (
            ('ce_upper_limit', 'collision_energy'),
            ('weight_upper_limit', 'molecular_weight'),
        ):
            if key in params:
                limit = params[key]
                if not math.isfinite(limit) or limit <= 0:
                    raise ValueError(f'{key} must be finite and positive.')
                encoder.normalize_features[feature]['max'] = limit
    return node, bond, setup, rt
