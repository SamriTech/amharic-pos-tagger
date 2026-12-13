"""Independent algorithm checks, not tests that merely repeat the implementation."""

from itertools import product
import math

import numpy as np
import pytest

from src.hmm_model import HMMModel
from src.viterbi import NoValidPathError, decode_detailed as decode
from src.toy_model import HAND_BACKPOINTERS, HAND_PATH, HAND_RAW_MAXIMA, make_toy_model


def exhaustive_optimum(words, model):
    """Independent exhaustive enumeration for tiny models (never used in production)."""
    best_score = -math.inf
    best_paths = []
    for path in product(range(len(model.tags)), repeat=len(words)):
        probability = float(model.pi[path[0]])
        for i, state in enumerate(path):
            probability *= float(model.B[state, model.word_index(words[i])])
            if i:
                probability *= float(model.A[path[i-1], state])
        score = math.log(probability) if probability else -math.inf
        if score > best_score + 1e-12:
            best_score, best_paths = score, [path]
        elif abs(score - best_score) <= 1e-12:
            best_paths.append(path)
    return best_score, best_paths


def test_fixed_hand_trace():
    result = decode(['ልጅ', 'ውሻ', 'አየ'], make_toy_model(), include_trace=True)
    np.testing.assert_allclose(result.scores, np.log(HAND_RAW_MAXIMA), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(result.backpointers, HAND_BACKPOINTERS)
    assert result.tags == HAND_PATH
    assert result.log_score == pytest.approx(math.log(.009408))


@pytest.mark.parametrize('seed', range(30))
def test_random_models_match_exhaustive_search(seed):
    rng = np.random.default_rng(seed)
    n_tags = 2 + seed % 2
    model = HMMModel(
        tags=tuple(f't{i}' for i in range(n_tags)), vocabulary=('x', 'y'),
        pi=rng.dirichlet(np.ones(n_tags)),
        A=rng.dirichlet(np.ones(n_tags), size=n_tags),
        B=rng.dirichlet(np.ones(3), size=n_tags), model_kind='test',
    )
    words = ('x', 'absent', 'y', 'x')[:1 + seed % 4]
    result = decode(words, model)
    score, optimal_paths = exhaustive_optimum(words, model)
    assert result.log_score == pytest.approx(score, abs=1e-12)
    assert result.tag_indices in optimal_paths


def test_backtracking_is_not_per_position_argmax():
    # At position 1 A looks best, but B->B wins the complete sequence.
    model = HMMModel(('A', 'B'), ('x', 'y'), np.array([.6, .4]),
                     np.array([[.9, .1], [.1, .9]]),
                     np.array([[.9, .01, .09], [.5, .4, .1]]), model_kind='test')
    result = decode(['x', 'y'], model, include_trace=True)
    assert np.argmax(result.scores[0]) == 0
    assert result.tags == ('B', 'B')
    assert result.tag_indices in exhaustive_optimum(['x', 'y'], model)[1]


def test_one_word_uses_initial_and_emission_only():
    model = make_toy_model()
    result = decode(['አየ'], model, include_trace=True)
    assert result.tags == ('V',)
    assert result.log_score == pytest.approx(math.log(.2 * .4))
    np.testing.assert_array_equal(result.backpointers, [[-1, -1]])


def test_unknown_words_keep_original_surface_form():
    model = make_toy_model()
    first = decode(['አበበ', 'ሮጠ'], model)
    second = decode(['ሌላአዲስቃል', 'ሮጠ'], model)
    assert first.words == ('አበበ', 'ሮጠ')
    assert first.unknown_mask == (True, False)
    assert first.word_indices == (model.unk_index, 3)
    assert first.tags == second.tags
    assert first.log_score == second.log_score


def test_all_unknown_and_literal_unk_are_supported():
    result = decode(['new', '<UNK>'], make_toy_model())
    assert result.unknown_mask == (True, True)
    assert len(result.tags) == 2 and math.isfinite(result.log_score)


def test_empty_sentence_convention():
    result = decode([], make_toy_model(), include_trace=True)
    assert result.tags == result.words == result.unknown_mask == ()
    assert result.log_score == 0
    assert result.scores.shape == result.backpointers.shape == (0, 2)


def test_exact_ties_follow_saved_tag_order():
    model = HMMModel(('first', 'second'), ('x',), np.array([.5, .5]),
                     np.full((2, 2), .5), np.full((2, 2), .5), model_kind='test')
    result = decode(['x']*5, model)
    assert result.tags == ('first',)*5


def test_zero_probability_states_do_not_create_nan_or_bogus_paths():
    model = HMMModel(('N', 'V'), ('x',), np.array([1., 0.]),
                     np.array([[0., 1.], [1., 0.]]),
                     np.array([[1., 0.], [1., 0.]]), model_kind='test')
    result = decode(['x', 'x', 'x'], model, include_trace=True)
    assert result.tags == ('N', 'V', 'N')
    assert not np.isnan(result.scores).any()
    assert result.backpointers[1, 0] == -1


def test_impossible_sentence_raises_instead_of_inventing_tags():
    model = HMMModel(('N',), ('x',), np.array([1.]), np.array([[1.]]), np.array([[1., 0.]]))
    with pytest.raises(NoValidPathError):
        decode(['unknown'], model)


def test_tiny_positive_probabilities_are_safe_in_log_space():
    model = HMMModel(('N',), ('x',), np.array([1.]), np.array([[1.]]), np.array([[1e-310, 1.]]))
    result = decode(['x']*10, model)
    assert math.isfinite(result.log_score)
    assert result.log_score == pytest.approx(10*math.log(1e-310))


@pytest.mark.parametrize('words', [[''], [None], [3]])
def test_invalid_tokens_rejected(words):
    with pytest.raises(ValueError):
        decode(words, make_toy_model())


def test_raw_text_rejected_to_protect_person1_tokenisation():
    with pytest.raises(TypeError):
        decode('ልጅ ሮጠ', make_toy_model())


def test_optional_trace_and_no_input_mutation():
    model = make_toy_model()
    original = model.B.copy()
    words = ['ልጅ', 'ሮጠ']
    result = decode(words, model)
    assert result.scores is None and result.backpointers is None
    assert words == ['ልጅ', 'ሮጠ']
    np.testing.assert_array_equal(original, model.B)
