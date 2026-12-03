"""Typed fragment definitions and their binding to the fixed molecular topology."""
from dataclasses import dataclass, field
from pathlib import Path
import re


@dataclass
class MoleculeType:
    name: str
    fragments: dict[int, list[int]] = field(default_factory=dict)
    topology_type: str | None = None
    molecule_ids: tuple[range, ...] | None = None


@dataclass
class Fragment:
    molecule: int  # topology slot, not the external molecule ID
    number: int
    atoms: list[int]  # zero-based local atom indices


@dataclass
class FragmentLayout:
    types: list[MoleculeType]
    molecule_types: list[str]
    cores: list[list[int]]
    fragments: list[Fragment]


def read_core(path):
    text = ' '.join(line.split('#', 1)[0] for line in Path(path).read_text().splitlines())
    tokens = re.split(r'[\s,]+', text.strip())
    if not tokens or any(not re.fullmatch('[1-9][0-9]*', t) for t in tokens):
        raise ValueError('fragment-file must contain positive one-based local atom numbers')
    indices = [int(t)-1 for t in tokens]
    if len(indices) != len(set(indices)):
        raise ValueError('fragment-file contains duplicate atom numbers')
    return indices


def validate_fragments(molecules, local):
    import numpy as np

    if not molecules or max(local) >= min(map(len, molecules)):
        raise ValueError('fragment-file atom number exceeds a complete molecule')
    if any(not np.array_equal(m.elements, molecules[0].elements) or not np.array_equal(m.names, molecules[0].names) for m in molecules):
        raise ValueError('one fragment-file currently requires identical molecules and consistent local atom ordering')
    if any(abs(float(m.charges.sum())) >= .01 for m in molecules):
        raise ValueError('this neutral closed-shell extraction requires neutral molecules')


def _ids(value):
    selected = []
    for token in value.replace(',', ' ').split():
        match = re.fullmatch(r'([1-9]\d*)(?:-([1-9]\d*))?', token)
        if not match:
            raise ValueError('molecule-ids expects positive IDs or inclusive ranges')
        start = int(match[1])
        end = int(match[2] or start)
        if end < start:
            raise ValueError('invalid descending molecule-ids range')
        selected.append(range(start, end + 1))
    if not selected:
        raise ValueError('empty molecule-ids')
    return tuple(selected)


def read_types(path):
    """Return typed blocks, or None for a legacy flat core file."""
    path = Path(path)
    lines = [line.partition('#')[0].strip() for line in path.read_text(encoding='utf-8-sig').splitlines()]
    if not any(line.startswith('$') for line in lines):
        return None
    types = {}
    block = None
    for n, line in enumerate(lines, 1):
        if not line:
            continue
        try:
            if line.lower() == '$end':
                if block is None:
                    raise ValueError('unexpected $end')
                block = None
                continue
            if line.startswith('$'):
                name = line[1:].strip()
                if block is not None or name in types or not name or any(c.isspace() for c in name):
                    raise ValueError('invalid, nested or duplicate molecule type')
                block = types[name] = MoleculeType(name)
                continue
            if block is None or '=' not in line:
                raise ValueError('expected key = value in a molecule type block')
            key, value = (part.strip() for part in line.split('=',1))
            if value.startswith(('"', "'")):
                if len(value)<2 or value[-1] != value[0]:
                    raise ValueError('unclosed quoted value')
                value = value[1:-1].strip()
            if key == 'topology-type' and block.topology_type is None and value:
                block.topology_type = value
            elif key == 'molecule-ids' and block.molecule_ids is None:
                block.molecule_ids = _ids(value)
            else:
                match = re.fullmatch(r'fragment_([1-9]\d*)', key)
                if not match or int(match[1]) in block.fragments:
                    raise ValueError(f'invalid or duplicate key {key}')
                atoms = value.replace(',', ' ').split()
                if any(not re.fullmatch(r'[1-9]\d*', x) for x in atoms):
                    raise ValueError('fragment atoms must be positive local integers')
                indices = [int(x)-1 for x in atoms]
                if len(set(indices)) != len(indices):
                    raise ValueError('duplicate atom in fragment')
                block.fragments[int(match[1])] = indices
        except ValueError as exc:
            raise ValueError(f'{path}:{n}: {exc}') from exc
    if block is not None or not types:
        raise ValueError(f'{path}: missing type block or $end')
    return list(types.values())


def bind_types(types, molecules, molecule_ids):
    explicit = {}
    known = set(molecule_ids)
    for block in types:
        for interval in block.molecule_ids or ():
            for identity in interval:
                if identity not in known or identity in explicit:
                    raise ValueError(f'unknown or multiply assigned molecule ID {identity}')
                explicit[identity] = block
    names, cores, fragments = [], [], []
    signatures = {}
    for slot, (identity, mol) in enumerate(zip(molecule_ids, molecules, strict=True)):
        block = explicit.get(identity)
        if block is None:
            native = set(map(str, getattr(mol, 'moltypes', ())))
            matches = [t for t in types if t.molecule_ids is None and (t.topology_type or t.name) in native]
            if not native and len(types)==1 and types[0].molecule_ids is None and not types[0].topology_type:
                matches = types
            if len(matches) != 1:
                raise ValueError(f'molecule {identity}, topology types {sorted(native)}: '
                                 'specify a matching type block, topology-type or molecule-ids')
            block = matches[0]
        signature = tuple(zip(map(str,mol.names), map(str,mol.elements), strict=True))
        if signatures.setdefault(block.name,signature) != signature:
            raise ValueError(f'inconsistent atom order/types within {block.name}, molecule {identity}')
        core = set()
        for number, atoms in sorted(block.fragments.items()):
            if atoms:
                if max(atoms)>=len(mol):
                    raise ValueError(f'{block.name} fragment_{number} exceeds molecule {identity} atom count')
                core.update(atoms)
                fragments.append(Fragment(slot,number,atoms))
        names.append(block.name)
        cores.append(sorted(core))
    return FragmentLayout(types,names,cores,fragments)
