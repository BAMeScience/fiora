"""Singly charged hydrogen rearrangements, independent of GNN channel order."""

import re
from dataclasses import dataclass
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import Descriptors

from fiora.MOL.constants import DEFAULT_MODES, H_PLUS_MASS, NEUTRAL_H_MASS

ELECTRON_MASS = NEUTRAL_H_MASS - H_PLUS_MASS
TRAIN_IONIZATION = ('legacy', 'charge', 'masked')
IONIZATION = (*TRAIN_IONIZATION, 'filtered')


class InsufficientHydrogenError(ValueError):
    """The requested precursor would lose more hydrogens than the molecule has."""


def validate_fragmentation_depth(depth: int, ionization: str) -> None:
    if depth < 1:
        raise ValueError('Fragmentation depth must be positive.')
    if ionization != 'legacy' and depth != 1:
        raise ValueError('Charge-aware ionization requires --fragmentation-depth 1.')


@lru_cache(maxsize=32)
def parse_ion(mode: str) -> tuple[int, int]:
    """Return hydrogen delta and target charge, e.g. [M-2H]- -> (-2, -1)."""
    if not isinstance(mode, str):
        raise ValueError(f'Expected a hydrogen ion mode, got {mode!r}')
    match = re.fullmatch(r'\[M(?:([+-])([1-9]\d*)?H)?\]([+-])', mode)
    if not match:
        raise ValueError(f'Unsupported hydrogen ion mode: {mode!r}')
    sign, count, charge = match.groups()
    delta = int(count or 1) if sign else 0
    return (-delta if sign == '-' else delta, 1 if charge == '+' else -1)


@dataclass(frozen=True)
class IonReference:
    """RDKit exact mass already includes the molecule's formal charge."""

    mass: float
    charge: int
    hydrogens: int

    @classmethod
    def from_mol(cls, mol):
        # Count bracket/implicit H plus separate protium atoms, not D or T.
        hydrogens = sum(
            atom.GetTotalNumHs()
            + int(atom.GetAtomicNum() == 1 and atom.GetIsotope() in (0, 1))
            for atom in mol.GetAtoms()
        )
        return cls(Descriptors.ExactMolWt(mol), Chem.GetFormalCharge(mol), hydrogens)

    def allows(self, mode: str) -> bool:
        delta, _ = parse_ion(mode)
        return self.hydrogens + delta >= 0

    def mz(self, mode: str) -> float:
        delta, charge = parse_ion(mode)
        return (
            self.mass + delta * NEUTRAL_H_MASS + (self.charge - charge) * ELECTRON_MASS
        )

    def mask(self) -> tuple[bool, ...]:
        # Hydrogen availability does not depend on the precursor polarity.
        return tuple(self.allows(mode) for mode in DEFAULT_MODES)


def fragment_mode(channel: str, precursor_mode: str) -> str:
    """The channel encodes the H shift; the precursor supplies the sign."""
    _, charge = parse_ion(precursor_mode)
    return channel[:-1] + ('+' if charge > 0 else '-')


def precursor_mz(mol, mode: str, ionization: str) -> float:
    if ionization not in IONIZATION or ionization == 'legacy':
        raise ValueError(
            f'Expected a charge-aware ionization policy, got {ionization!r}'
        )
    reference = IonReference.from_mol(mol)
    if ionization in ('filtered', 'masked') and not reference.allows(mode):
        raise InsufficientHydrogenError(f'Insufficient hydrogen for precursor {mode}')
    return reference.mz(mode)
