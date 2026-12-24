import numpy as np

from fiora.MOL.constants import DEFAULT_DALTON


def cosine(vec, vec_other):
    # A spectrum without retained peaks must not disappear from the mean.
    denominator = np.linalg.norm(vec) * np.linalg.norm(vec_other)
    if denominator == 0:
        return 0.0
    return np.dot(vec, vec_other) / denominator


def cosine_bias_alt(vec, vec_other, cosine_precomputed=None):
    if not cosine_precomputed:
        cosine_precomputed = cosine(vec, vec_other)

    if cosine_precomputed <= 0.0:
        return 1.0
    bias = np.sqrt(
        np.square(np.dot(vec, vec_other))
        / np.square(np.linalg.norm(vec) * np.linalg.norm(vec_other))
    )
    return bias / cosine_precomputed


def cosine_bias(vec, vec_other, cosine_precomputed=None):
    if not cosine_precomputed:
        cosine_precomputed = cosine(vec, vec_other)

    if cosine_precomputed <= 0.0:
        return 1.0
    vec = vec / np.linalg.norm(vec)
    vec_other = vec_other / np.linalg.norm(vec_other)

    bias = np.sqrt(
        np.dot(np.square(vec), np.square(vec_other))
    )  # wrong: bias = np.sqrt(np.square(np.dot(vec, vec_other)) / (np.square(np.linalg.norm(vec)) * np.square(np.linalg.norm(vec_other))))
    return bias / cosine_precomputed


def create_mz_map(mz, mz_other, tolerance):
    mz_unique = np.sort(np.unique(mz + mz_other))
    bin_map = dict(zip(mz_unique, range(len(mz_unique))))

    for i, mz in enumerate(mz_unique[:-1]):
        if (
            abs(mz_unique[i + 1] - mz) < tolerance
        ):  # TODO this may lead to continuous mz matches that lie >tolerance apart on the edges
            bin_map[mz_unique[i + 1]] = bin_map[mz]  # TODO remove unmapped bins

    return bin_map


def spectral_cosine(
    spec,
    spec_ref,
    tolerance=DEFAULT_DALTON,
    transform=None,
    with_bias=False,
    remove_mz: float | None = None,
):
    mz_map = create_mz_map(spec['mz'], spec_ref['mz'], tolerance=tolerance)
    vec, vec_ref = np.zeros(len(mz_map)), np.zeros(len(mz_map))

    bins = list(map(mz_map.get, spec['mz']))
    bins_ref = list(map(mz_map.get, spec_ref['mz']))

    np.add.at(vec, bins, spec['intensity'])  # vec.put(bins, spec["intensity"])
    np.add.at(vec_ref, bins_ref, spec_ref['intensity'])

    # zero out specific mz value, e.g. precursor m/z
    if remove_mz is not None:
        for mz, index in mz_map.items():
            if abs(remove_mz - mz) < tolerance:
                vec[index] = 0
                vec_ref[index] = 0
                break

    if transform:
        vec = transform(vec)
        vec_ref = transform(vec_ref)

    cos = cosine(vec, vec_ref)
    if with_bias:
        bias = cosine_bias(vec, vec_ref, cosine_precomputed=cos)
        return cos, bias
    return cos


def spectral_reflection_cosine(
    spec, spec_ref, tolerance=DEFAULT_DALTON, transform=None, with_bias=False
):
    mz_map = create_mz_map(spec['mz'], spec_ref['mz'], tolerance=tolerance)
    vec, vec_ref = np.zeros(len(mz_map)), np.zeros(len(mz_map))

    bins = list(map(mz_map.get, spec['mz']))
    bins_ref = list(map(mz_map.get, spec_ref['mz']))

    np.add.at(vec, bins, spec['intensity'])  # vec.put(bins, spec["intensity"])
    np.add.at(vec_ref, bins_ref, spec_ref['intensity'])

    # Reflection score: Remove values that are not matched with the reference values
    unmatched_bins = [b for b in bins if b not in bins_ref]
    vec.put(unmatched_bins, 0.0)

    if transform:
        vec = transform(vec)
        vec_ref = transform(vec_ref)

    cos = cosine(vec, vec_ref)
    if with_bias:
        bias = cosine_bias(vec, vec_ref, cosine_precomputed=cos)
        return cos, bias
    return cos


#### TODO TEST THIS
def reweighted_dot(
    spec, spec_ref, int_pow=0.5, mz_pow=0.5, tolerance=DEFAULT_DALTON, with_bias=False
):
    mz_map = create_mz_map(spec['mz'], spec_ref['mz'], tolerance=tolerance)
    vec, vec_ref = np.zeros(len(mz_map)), np.zeros(len(mz_map))

    bins = list(map(mz_map.get, spec['mz']))
    bins_ref = list(map(mz_map.get, spec_ref['mz']))

    spec['mz_int'] = [
        np.power(spec['intensity'][i], int_pow) * np.power(mz, mz_pow)
        for i, mz in enumerate(spec['mz'])
    ]
    spec_ref['mz_int'] = [
        np.power(spec_ref['intensity'][i], int_pow) * np.power(mz, mz_pow)
        for i, mz in enumerate(spec_ref['mz'])
    ]

    np.add.at(vec, bins, spec['mz_int'])
    np.add.at(vec_ref, bins_ref, spec_ref['mz_int'])

    cos = cosine(vec, vec_ref)
    if with_bias:
        bias = cosine_bias(vec, vec_ref, cosine_precomputed=cos)
        return cos, bias
    return cos
