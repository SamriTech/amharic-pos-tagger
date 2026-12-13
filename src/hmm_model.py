"""Validated, explicit interface for Person 2's saved probability arrays.

A[previous_tag, current_tag]; B[tag, word]. The last emission column is
<UNK>, after the ordinary retained vocabulary. Nothing is estimated here.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class HMMModel:
    tags: tuple[str, ...]
    vocabulary: tuple[str, ...]
    pi: np.ndarray
    A: np.ndarray
    B: np.ndarray
    unk_token: str = '<UNK>'
    model_kind: str = 'unspecified'
    _word_ids: Mapping[str, int] = field(init=False, repr=False, compare=False)
    _log_arrays: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for name in ('tags', 'vocabulary'):
            values = getattr(self, name)
            if isinstance(values, (str, bytes)):
                raise ValueError(f'{name} must be a sequence of strings')
            values = tuple(values)
            if any(not isinstance(x, str) or not x for x in values):
                raise ValueError(f'{name} must contain nonempty strings')
            if len(set(values)) != len(values):
                raise ValueError(f'{name} contains duplicate labels')
            object.__setattr__(self, name, values)
        if not self.tags:
            raise ValueError('At least one tag is required')
        if not isinstance(self.unk_token, str) or not self.unk_token:
            raise ValueError('unk_token must be a nonempty string')
        if self.unk_token in self.vocabulary:
            raise ValueError('vocabulary excludes <UNK>; B has one extra column for it')
        if not isinstance(self.model_kind, str) or not self.model_kind:
            raise ValueError('model_kind must be a nonempty string')
        tag_count, word_count = len(self.tags), len(self.vocabulary) + 1
        shapes = {'pi': (tag_count,), 'A': (tag_count, tag_count), 'B': (tag_count, word_count)}
        for name, shape in shapes.items():
            source = np.asarray(getattr(self, name))
            if source.dtype.kind not in 'fiu':
                raise ValueError(f'{name} must contain real numeric probabilities')
            values = np.array(source, dtype=np.float64, copy=True)
            if values.shape != shape:
                raise ValueError(f'{name} shape must be {shape}; received {values.shape}')
            if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
                raise ValueError(f'{name} probabilities must be finite and between 0 and 1')
            if not np.allclose(values.sum(axis=-1), 1.0, rtol=0, atol=1e-8):
                raise ValueError(f'{name} probability distribution(s) must sum to 1')
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        object.__setattr__(self, '_word_ids', MappingProxyType({w: i for i, w in enumerate(self.vocabulary)}))
        # Prepare logs once when loading the model, rather than once per sentence.
        with np.errstate(divide='ignore'):
            logs = tuple(np.log(values) for values in (self.pi, self.A, self.B))
        for values in logs:
            values.setflags(write=False)
        object.__setattr__(self, '_log_arrays', logs)

    @property
    def unk_index(self) -> int:
        return len(self.vocabulary)

    def word_index(self, word: str) -> int:
        return self._word_ids.get(word, self.unk_index)

    def log_parameters(self):
        # Exact zeros represent impossible events. Preserve them as -inf, never NaN.
        return self._log_arrays


def save_model(model: HMMModel, directory: str | Path) -> None:
    """Save the model contract, without training or changing any probabilities."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        'schema_version': 1,
        'tag_order': list(model.tags),
        'vocabulary': list(model.vocabulary),
        'unk_token': model.unk_token,
        'model_kind': model.model_kind,
        'transition_axes': ['previous_tag', 'current_tag'],
        'emission_columns': 'vocabulary followed by unk_token',
    }
    np.savez(directory / 'parameters.npz', pi=model.pi, A=model.A, B=model.B)
    (directory / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def load_model(directory: str | Path) -> HMMModel:
    """Load the team's actual model or the earlier teaching model schema."""
    directory = Path(directory)
    meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    if isinstance(meta, dict) and {'tags', 'vocab', 'word_to_idx', 'unk_idx'} <= meta.keys():
        from .cli import load_model as load_team_model
        from .viterbi import prepare_model
        return prepare_model(load_team_model(str(directory)))
    if not isinstance(meta, dict) or meta.get('schema_version') != 1:
        raise ValueError('Expected model metadata schema_version 1')
    required = {'tag_order', 'vocabulary', 'unk_token', 'model_kind', 'transition_axes', 'emission_columns'}
    if not required <= meta.keys():
        raise ValueError(f'Missing metadata keys: {sorted(required - meta.keys())}')
    if not isinstance(meta['tag_order'], list) or not isinstance(meta['vocabulary'], list):
        raise ValueError('tag_order and vocabulary must be JSON lists')
    if meta['transition_axes'] != ['previous_tag', 'current_tag']:
        raise ValueError('A must use [previous_tag, current_tag] axes')
    if meta['emission_columns'] != 'vocabulary followed by unk_token':
        raise ValueError('B columns must be vocabulary followed by unk_token')
    with np.load(directory / 'parameters.npz', allow_pickle=False) as data:
        if not {'pi', 'A', 'B'} <= set(data.files):
            raise ValueError('parameters.npz must contain pi, A and B')
        return HMMModel(
            tags=meta['tag_order'], vocabulary=meta['vocabulary'],
            pi=data['pi'], A=data['A'], B=data['B'],
            unk_token=meta['unk_token'], model_kind=meta['model_kind'],
        )
