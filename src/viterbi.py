"""First-order Viterbi in natural-log space, implemented from scratch.

Time: O(n * |T|^2). DP/backpointer working memory: O(n * |T|).
The model and its logarithms additionally occupy O(|T|^2 + |T| * (|V|+1)).
No END state is introduced: termination follows the assignment's final argmax.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Sequence

import numpy as np

from .hmm_model import HMMModel


class NoValidPathError(ValueError):
    """All possible tag paths have probability zero for this input."""


def prepare_model(model: dict | HMMModel) -> HMMModel:
    """Adapt Person 1/2's actual dictionary without changing any label or column.

    The validated snapshot is cached per dictionary. Arrays and mapping containers
    become read-only to prevent accidental in-place mutation after preparation.
    Replacing a model field invalidates the cache and triggers validation again.
    """
    if isinstance(model, HMMModel):
        return model
    if not isinstance(model, dict):
        raise TypeError('Expected the team model dictionary or an HMMModel')
    required = ('tags', 'tag_to_idx', 'vocab', 'word_to_idx', 'unk_token', 'unk_idx', 'pi', 'A', 'B')
    missing = [key for key in required if key not in model]
    if missing:
        raise ValueError(f'Missing model fields: {missing}')
    signature_keys = required + ('log_pi', 'log_A', 'log_B')
    signature = tuple(id(model.get(key)) for key in signature_keys)
    cached = model.get('_viterbi_prepared')
    if cached is not None and cached[0] == signature:
        return cached[1]

    tags = tuple(model['tags'])
    if dict(model['tag_to_idx']) != {tag: i for i, tag in enumerate(tags)}:
        raise ValueError('tag_to_idx disagrees with saved tag order')
    mapping = dict(model['word_to_idx'])
    if any(type(index) is not int for index in mapping.values()):
        raise ValueError('word_to_idx indices must be integers')
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError('word_to_idx must contain unique contiguous indices starting at zero')
    vocabulary = tuple(sorted(mapping, key=mapping.get))
    if set(vocabulary) != set(model['vocab']):
        raise ValueError('vocab and word_to_idx disagree')
    if model['unk_idx'] != len(vocabulary):
        raise ValueError('unk_idx must follow the ordinary vocabulary exactly once')
    prepared = HMMModel(tags, vocabulary, model['pi'], model['A'], model['B'],
                        unk_token=model['unk_token'], model_kind=model.get('model_kind', 'trained'))
    for key, expected in zip(('log_pi', 'log_A', 'log_B'), prepared.log_parameters()):
        if key in model:
            supplied = np.asarray(model[key])
            if supplied.shape != expected.shape or not np.allclose(supplied, expected, rtol=0, atol=1e-12):
                raise ValueError(f'{key} disagrees with the saved probabilities')
    # Own the read-only arrays and immutable mappings; no fitting or retokenising.
    model['tags'] = prepared.tags
    model['tag_to_idx'] = MappingProxyType({tag: i for i, tag in enumerate(prepared.tags)})
    model['vocab'] = frozenset(prepared.vocabulary)
    model['word_to_idx'] = MappingProxyType({word: i for i, word in enumerate(prepared.vocabulary)})
    for key in ('pi', 'A', 'B'):
        model[key] = getattr(prepared, key)
    for key, values in zip(('log_pi', 'log_A', 'log_B'), prepared.log_parameters()):
        model[key] = values
    signature = tuple(id(model.get(key)) for key in signature_keys)
    model['_viterbi_prepared'] = (signature, prepared)
    return prepared


@dataclass(frozen=True)
class DecodeResult:
    words: tuple[str, ...]
    tags: tuple[str, ...]
    tag_indices: tuple[int, ...]
    word_indices: tuple[int, ...]
    unknown_mask: tuple[bool, ...]
    log_score: float
    scores: np.ndarray | None = None
    backpointers: np.ndarray | None = None


def decode_detailed(words: Sequence[str], model: dict | HMMModel, *, include_trace: bool = False) -> DecodeResult:
    """Return the highest-joint-probability tag path for one tokenised sentence.

    Token boundaries and spellings are never modified. Missing words map to
    the saved <UNK> column; original words remain in the returned result.
    Exact argmax ties select the first predecessor/final tag in model order.
    This is a local tie convention, not lexicographic ordering of whole paths.
    The empty input returns the empty path with log-score 0 by convention.
    """
    model = prepare_model(model)
    if isinstance(words, (str, bytes)):
        raise TypeError('Pass a list/tuple of tokens from Person 1, not raw text')
    words = tuple(words)
    if any(not isinstance(w, str) or not w for w in words):
        raise ValueError('Each token must be a nonempty string')
    n, tag_count = len(words), len(model.tags)
    word_ids = tuple(model.word_index(w) for w in words)
    unknown = tuple(i == model.unk_index for i in word_ids)
    scores = np.full((n, tag_count), -np.inf, dtype=np.float64)
    backpointers = np.full((n, tag_count), -1, dtype=np.int64)
    if n == 0:
        scores.setflags(write=False)
        backpointers.setflags(write=False)
        return DecodeResult(words, (), (), word_ids, unknown, 0.0,
                            scores if include_trace else None,
                            backpointers if include_trace else None)

    log_pi, log_A, log_B = model.log_parameters()

    # 1. INITIALISATION: V_1(t) = log pi(t) + log B(t, w_1).
    scores[0, :] = log_pi + log_B[:, word_ids[0]]

    # 2. RECURSION and BACKPOINTERS: maximise over the PREVIOUS tag.
    for position in range(1, n):
        for current_tag in range(tag_count):
            candidates = scores[position - 1, :] + log_A[:, current_tag]
            previous_tag = int(np.argmax(candidates))
            scores[position, current_tag] = candidates[previous_tag] + log_B[current_tag, word_ids[position]]
            # -1 explicitly marks an unreachable state; it must never be backtracked.
            if np.isfinite(scores[position, current_tag]):
                backpointers[position, current_tag] = previous_tag

    # 3. TERMINATION: final tag = argmax of the last score row.
    last_tag = int(np.argmax(scores[-1, :]))
    log_score = float(scores[-1, last_tag])
    if not np.isfinite(log_score):
        raise NoValidPathError('No nonzero-probability tag sequence exists for this sentence')

    # 4. BACKTRACKING: recover a globally optimal path, not per-token argmaxes.
    path = [last_tag]
    for position in range(n - 1, 0, -1):
        previous_tag = int(backpointers[position, path[-1]])
        if previous_tag < 0:
            raise RuntimeError('Internal error: optimal path reached an unset backpointer')
        path.append(previous_tag)
    path.reverse()
    scores.setflags(write=False)
    backpointers.setflags(write=False)
    return DecodeResult(
        words, tuple(model.tags[t] for t in path), tuple(path), word_ids,
        unknown, log_score, scores if include_trace else None,
        backpointers if include_trace else None,
    )


def decode(words: list[str], model: dict | HMMModel) -> tuple[list[str], float]:
    """Public team interface consumed by src.cli and src.train (no retraining)."""
    result = decode_detailed(words, model)
    return list(result.tags), result.log_score
