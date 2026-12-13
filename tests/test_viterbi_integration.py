"""Person 3 checks for the actual Person 1/2 interfaces and saved model."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.cli import load_model, tag_sentence
from src.toy_model import make_toy_model
from src.hmm_model import load_model as load_numeric_model, save_model
from src.train import _fallback_viterbi_decode, build_model_dict, resolve_decoder
from src.viterbi import decode, decode_detailed, prepare_model


ROOT = Path(__file__).resolve().parents[1]


def toy_dict():
    model = make_toy_model()
    logs = model.log_parameters()
    params = {key: getattr(model, key) for key in ('pi', 'A', 'B')}
    params.update(dict(zip(('log_pi','log_A','log_B'), logs)))
    return build_model_dict(model.tags, model.vocabulary,
                            {w:i for i,w in enumerate(model.vocabulary)}, model.unk_index, params)


def test_public_interface_and_trainer_choose_viterbi():
    model = toy_dict()
    tags, score = decode(['ልጅ', 'ውሻ', 'አየ'], model)
    assert tags == ['N', 'N', 'V'] and isinstance(score, float)
    assert resolve_decoder() == (decode, 'src.viterbi.decode')


def test_cached_preparation_is_immutable_and_invalidates_on_replacement():
    model = toy_dict()
    first = prepare_model(model)
    assert prepare_model(model) is first
    with pytest.raises(ValueError):
        model['A'][0,0] = .9
    with pytest.raises(TypeError):
        model['word_to_idx']['new'] = 10
    model['pi'] = np.array([.1, .9])
    model['log_pi'] = np.log(model['pi'])
    assert prepare_model(model) is not first
    np.testing.assert_array_equal(prepare_model(model).pi, [.1, .9])


@pytest.mark.parametrize('fault', ['tag_order', 'unk', 'mapping', 'vocab', 'log', 'negative', 'shape'])
def test_invalid_team_model_is_rejected(fault):
    model = toy_dict()
    if fault == 'tag_order': model['tags'] = ['V','N']
    elif fault == 'unk': model['unk_idx'] = 0
    elif fault == 'mapping': model['word_to_idx']['ልጅ'] = 2
    elif fault == 'vocab': model['vocab'] = {'wrong'}
    elif fault == 'log': model['log_A'] = np.ones((2,2))
    elif fault == 'negative': model['pi'] = np.array([-1., 2.])
    elif fault == 'shape': model['B'] = np.ones((3,1))
    with pytest.raises(ValueError): prepare_model(model)


def test_real_model_uses_all_original_tags_and_matches_fallback():
    model = load_model(str(ROOT/'model'))
    assert len(model['tags']) == 31
    words = ['የሚበልጡ', 'መራጮች', 'ተመዝግበዋል', '።']
    expected_tags, expected_score = _fallback_viterbi_decode(words, model)
    tags, score = decode(words, model)
    assert tags == expected_tags
    assert score == pytest.approx(expected_score, abs=1e-12)
    assert prepare_model(model).tags == tuple(model['tags'])


def test_cli_retains_person1_tokenisation_and_unknown_marking():
    model = load_model(str(ROOT/'model'))
    words, tags, score, unknown = tag_sentence('ይህ አዲስቃል፫፫፫፫ ነው።', model, decode)
    assert words == ['ይህ','አዲስቃል፫፫፫፫','ነው','።']
    assert unknown[1] and len(tags) == len(words) and np.isfinite(score)


def test_cli_text_and_batch_work_with_saved_model(tmp_path):
    for args in [
        ['--text','ልጅ ሮጠ።'],
        ['--input-file',str(ROOT/'data/demo_sentences.txt'),'--output-tsv',str(tmp_path/'demo.tsv')],
    ]:
        result = subprocess.run([sys.executable,'-m','src.cli','--model-dir',str(ROOT/'model'),*args],
                                cwd=ROOT,capture_output=True,text=True)
        assert result.returncode == 0, result.stderr
        assert 'log score' in result.stdout
    assert len((tmp_path/'demo.tsv').read_text(encoding='utf-8').splitlines()) > 5


def test_cli_interactive_mode():
    result = subprocess.run([sys.executable,'-m','src.cli','--model-dir',str(ROOT/'model')],
                            cwd=ROOT,input='ልጅ ሮጠ።\n\n',capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    assert 'log score' in result.stdout and 'Exiting' in result.stdout


def test_both_saved_model_schemas_are_supported(tmp_path):
    actual=load_numeric_model(ROOT/'model')
    assert len(actual.tags)==31 and actual.unk_index==12122
    toy=make_toy_model()
    save_model(toy,tmp_path)
    restored=load_numeric_model(tmp_path)
    assert restored.model_kind=='toy'
    np.testing.assert_array_equal(restored.B,toy.B)
