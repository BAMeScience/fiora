#! /usr/bin/env python
import argparse
import importlib.resources as resources
import math
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', category=SyntaxWarning)

import pandas as pd
from rdkit import RDLogger
from tqdm.auto import tqdm

import fiora.IO.mgfWriter as mgfWriter
import fiora.IO.mspWriter as mspWriter
from fiora.GNN.encoders import build_feature_encoders
from fiora.GNN.FioraModel import FioraModel
from fiora.MOL.ionization import IONIZATION, InsufficientHydrogenError
from fiora.MOL.Metabolite import Metabolite
from fiora.MS.ms_utility import merge_duplicate_peaks
from fiora.MS.SimulationFramework import SimulationFramework

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings(
    'ignore', category=UserWarning, message='TypedStorage is deprecated'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='fiora-predict',
        description=(
            'Fiora is an in silico fragmentation framework, which predicts peaks and '
            'simulates tandem mass spectra including features such as retention time '
            'and collision cross sections. Use this script for spectrum predictions '
            'with a (pre-)trained model.'
        ),
        epilog='Disclaimer:\nNo prediction software is perfect. Use with caution.',
    )
    parser.add_argument(
        '-i',
        '--input',
        help='Input file containing molecular structures (SMILES/InChi) and metadata (.csv file)',
        type=str,
        required=True,
    )
    parser.add_argument(
        '-o',
        '--output',
        help='Output file path (.mgf/.msp file)',
        type=str,
        required=True,
    )
    parser.add_argument(
        '--model',
        help='Path to prediction model (.pt file)',
        type=str,
        default='default',
    )
    parser.add_argument(
        '--dev',
        help='Device to the model. For example cuda:0 for GPU number 0.',
        type=str,
        default='cpu',
    )
    parser.add_argument(
        '--ionization',
        choices=IONIZATION,
        help='Override the checkpoint ionization policy (older checkpoints: legacy).',
    )
    parser.add_argument(
        '--min_prob',
        help='Absolute fragment probability cutoff before export (default: 0.001).',
        type=float,
        default=0.001,
    )
    parser.add_argument(
        '--min-relative-intensity',
        type=float,
        metavar='FRACTION',
        default=0.0,
        help='Keep peaks at or above this fraction of the base peak after merging (0 to 1).',
    )
    parser.add_argument(
        '--normalize-intensity',
        type=float,
        metavar='TARGET',
        help='Scale each exported spectrum so its strongest peak has this intensity.',
    )

    parser.add_argument(
        '--rt',
        action=argparse.BooleanOptionalAction,
        help='Predict retention time',
        default=False,
    )
    parser.add_argument(
        '--ccs',
        action=argparse.BooleanOptionalAction,
        help='Predict collison cross section',
        default=False,
    )
    parser.add_argument(
        '--annotation',
        action=argparse.BooleanOptionalAction,
        help='Annotate predicted peaks with SMILES strings',
        default=False,
    )
    parser.add_argument(
        '--merge-peaks',
        action='store_true',
        help='Sum duplicate m/z peaks at export and keep the strongest annotation.',
    )
    parser.add_argument(
        '--error-smiles',
        type=Path,
        metavar='CSV',
        help='Write rejected input rows and their rejection reasons to this CSV.',
    )
    parser.add_argument(
        '--progress',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Show progress during molecule preparation and prediction.',
    )
    parser.add_argument(
        '--verbose',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Print status messages and warnings (default: enabled).',
    )
    parser.add_argument(
        '-q',
        '--quiet',
        action='store_false',
        dest='verbose',
        help='Suppress status messages and progress bars (same as --no-verbose).',
    )
    parser.add_argument(
        '--debug',
        action=argparse.BooleanOptionalAction,
        help='Receive debug information',
        default=False,
    )
    args = parser.parse_args()
    if not 0 <= args.min_relative_intensity <= 1:
        parser.error('--min-relative-intensity must be between 0 and 1.')
    if args.normalize_intensity is not None and not (
        0 < args.normalize_intensity < math.inf
    ):
        parser.error('--normalize-intensity must be finite and positive.')
    if not args.output.endswith(('.msp', '.mgf')):
        if args.verbose:
            print(
                f'Warning: Unknown output format {args.output}. Writing results to {args.output}.mgf instead.'
            )
        args.output += '.mgf'
    if args.error_smiles is not None:
        for path in (Path(args.input), Path(args.output)):
            if args.error_smiles.resolve() == path.resolve() or (
                path.exists()
                and args.error_smiles.exists()
                and args.error_smiles.samefile(path)
            ):
                parser.error(
                    '--error-smiles must differ from the input and spectrum output paths.'
                )
    return args


def update_args_with_model_params(
    args: argparse.Namespace, model_params: dict
) -> argparse.Namespace:
    for prop in ('rt', 'ccs'):
        if getattr(args, prop) and not model_params.get(f'{prop}_supported', True):
            if args.verbose:
                print(
                    f'Warning: Model does not support {prop.upper()} prediction. Ignoring --{prop}.'
                )
            setattr(args, prop, False)
    return args


def print_model_messages(model_params: dict) -> None:
    if 'version' in model_params.keys():
        print('\n-----Model-----')
        print(model_params['version'])
        print('---------------')
    if 'disclaimer' in model_params.keys():
        dis_msg = model_params['disclaimer']
        print(f'\nDisclaimer: {dis_msg}')


metadata_key_map = {
    'name': 'Name',
    'collision_energy': 'CE',
    'instrument': 'Instrument_type',
    'precursor_mode': 'Precursor_type',
}


def _prepare_structure(smiles, node_encoder, bond_encoder):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError('Missing SMILES')
    try:
        mol = Metabolite(smiles)
    except AssertionError as exc:
        raise ValueError('Invalid SMILES') from exc
    if not mol.is_single_connected_structure():
        raise ValueError('Disconnected structure')
    if not mol.MOL.GetNumBonds():
        raise ValueError('Structure has no bonds')
    for bond in mol.MOL.GetBonds():
        if bond.GetBondType().name not in bond_encoder.sets['bond_type']:
            raise ValueError(f'Unsupported bond type: {bond.GetBondType().name}')
    mol.create_molecular_structure_graph()
    mol.compute_graph_attributes(node_encoder, bond_encoder)
    mol.fragment_MOL(depth=1)
    return mol


def _parse_collision_energy(value):
    try:
        energy = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Invalid collision energy') from exc
    if not math.isfinite(energy):
        raise ValueError('Invalid collision energy')
    return energy


def build_metabolites(df: pd.DataFrame, model_params: dict, *, progress=False):
    node_encoder, bond_encoder, setup_encoder, rt_encoder = build_feature_encoders(
        model_params
    )

    rows = df[['SMILES', *metadata_key_map.values()]].itertuples(index=False, name=None)
    ionization = model_params.get('ionization', 'legacy')
    valid, molecules, masses, errors = [], [], [], {}
    for pos, (smiles, *values) in enumerate(
        tqdm(rows, total=len(df), desc='Prepare molecules', disable=not progress)
    ):
        summary = dict(zip(metadata_key_map, values, strict=True))
        try:
            mol = _prepare_structure(smiles, node_encoder, bond_encoder)
            summary['collision_energy'] = _parse_collision_energy(
                summary['collision_energy']
            )
        except ValueError as exc:
            errors[pos] = str(exc)
            continue
        # A category or model mismatch is not a bad SMILES. Fail visibly.
        mol.add_metadata(summary, setup_encoder, rt_encoder)
        try:
            mass = mol.get_theoretical_precursor_mz(ionization=ionization)
        except InsufficientHydrogenError as exc:
            errors[pos] = str(exc)
            continue
        valid.append(pos)
        molecules.append(mol)
        masses.append(mass)

    prepared = df.iloc[valid].copy()
    prepared['CE'] = [mol.metadata['collision_energy'] for mol in molecules]
    prepared['Precursor_MZ'] = masses
    prepared['Metabolite'] = molecules
    prepared['summary'] = [mol.metadata for mol in molecules]
    rejected = df.iloc[list(errors)].copy()
    reason_column = 'reason'
    while reason_column in rejected.columns:
        reason_column = 'fiora_' + reason_column
    rejected[reason_column] = list(errors.values())
    return prepared, rejected


def _export_spectrum(
    peaks, version, merge, *, min_relative_intensity=0.0, normalize_intensity=None
):
    """Apply export options to final intensities without changing model predictions."""
    alternatives = []
    if merge:
        peaks, alternatives = merge_duplicate_peaks(peaks)

    if min_relative_intensity or normalize_intensity is not None:
        base_peak = max(peaks['intensity'], default=0.0)
        if min_relative_intensity:
            cutoff = min_relative_intensity * base_peak
            keep = [i for i, value in enumerate(peaks['intensity']) if value >= cutoff]
            peaks = {key: [values[i] for i in keep] for key, values in peaks.items()}
            if alternatives:
                retained = set(peaks['mz'])
                alternatives = [item for item in alternatives if item[0] in retained]
        if normalize_intensity is not None and base_peak > 0:
            peaks = {
                **peaks,
                'intensity': [
                    value / base_peak * normalize_intensity
                    for value in peaks['intensity']
                ],
            }

    comment = f'In silico generated spectrum by {version}'
    if alternatives:
        comment += '; additional SMILES by m/z: ' + ', '.join(
            f'{mz}: {count}' for mz, count in alternatives
        )
    return peaks, f'"{comment}"'


def prepare_output(args, df, model):
    df['Formula'] = df['Metabolite'].apply(lambda x: x.Formula)

    # Rename certain columns
    if 'RT_pred' in df.columns:
        df['RETENTIONTIME'] = df['RT_pred']
    df['PRECURSOR_MZ'] = df['Precursor_MZ']
    df['FORMULA'] = df['Formula']
    if 'CCS_pred' in df.columns:
        df['CCS'] = df['CCS_pred']
    version = (
        model.model_params['version']
        if 'version' in model.model_params
        else '(pre-release version v0.0.0)'
    )
    df['peaks'], df['Comment'] = zip(
        *(
            _export_spectrum(
                peaks,
                version,
                args.merge_peaks,
                min_relative_intensity=args.min_relative_intensity,
                normalize_intensity=args.normalize_intensity,
            )
            for peaks in df['sim_peaks']
        )
    )
    df['COMMENT'] = df['Comment']

    # Write output file
    if args.output.endswith('.msp'):
        df['Collision_energy'] = df['CE']
        headers = [
            'Name',
            'SMILES',
            'Formula',
            'Precursor_MZ',
            'Precursor_type',
            'Instrument_type',
            'Collision_energy',
        ]
        if args.rt:
            headers.append('RETENTIONTIME')
        if args.ccs:
            headers.append('CCS')
        headers.append('Comment')
        mspWriter.write_msp(
            df,
            path=args.output,
            write_header=True,
            headers=headers,
            annotation=args.annotation,
        )
    else:
        headers = [
            'TITLE',
            'SMILES',
            'FORMULA',
            'PRECURSOR_MZ',
            'PRECURSORTYPE',
            'COLLISIONENERGY',
            'INSTRUMENTTYPE',
        ]
        if args.rt:
            headers.append('RETENTIONTIME')
        if args.ccs:
            headers.append('CCS')
        headers.append('COMMENT')
        mgfWriter.write_mgf(
            df,
            path=args.output,
            write_header=True,
            headers=headers,
            header_map={
                'TITLE': 'Name',
                'PRECURSORTYPE': 'Precursor_type',
                'INSTRUMENTTYPE': 'Instrument_type',
                'COLLISIONENERGY': 'CE',
            },
            annotation=args.annotation,
        )


def main() -> None:
    args = parse_args()
    if args.verbose and args.debug:
        print(f'Running fiora prediction with the following parameters: {args}\n')

    # Load model
    if args.model == 'default':
        with resources.as_file(
            resources.files('fiora.resources.models').joinpath('fiora_OS_v1.0.0.pt')
        ) as model_path:
            args.model = str(model_path)

    try:
        model = FioraModel.load_from_state_dict(args.model)
    except Exception as exc:
        raise SystemExit(
            f'Error: Failed loading from model from state dict. Caused by: {exc}.'
        )

    if args.ionization:
        model.model_params['ionization'] = args.ionization
    if args.verbose:
        print_model_messages(model.model_params)
    args = update_args_with_model_params(args, model.model_params)

    model.eval()
    model = model.to(args.dev)

    # Set up Fiora
    fiora = SimulationFramework(None, dev=args.dev)

    # Preserve identifiers and literal values such as "NA" in the rejection report.
    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)

    # Construct molecular structure graphs and fragmentation trees
    progress = args.verbose and args.progress
    df, invalid_df = build_metabolites(df, model.model_params, progress=progress)
    if args.error_smiles is not None:
        invalid_df.to_csv(args.error_smiles, index=False)
    if args.verbose and not invalid_df.empty:
        print(f'Warning: Skipped {len(invalid_df)} invalid or unsupported input rows.')
        if args.debug:
            reason_column = invalid_df.columns[-1]
            print(invalid_df[['Name', 'SMILES', reason_column]].to_string(index=False))
        elif args.error_smiles is None:
            print(
                'Use --debug for details or --error-smiles CSV to save rejected rows.'
            )
    if df.empty:
        raise SystemExit('No valid molecules to predict. Check the input rows.')

    # Simulate compound fragmentation
    df = fiora.simulate_all(
        df,
        model,
        groundtruth=False,
        min_intensity=args.min_prob,
        progress=progress,
        progress_desc='Predict spectra',
    )

    # Prepare Output
    prepare_output(args, df, model)
    if args.verbose:
        print(f'Finished prediction. Exported MS/MS spectra to {args.output}.')


if __name__ == '__main__':
    main()
