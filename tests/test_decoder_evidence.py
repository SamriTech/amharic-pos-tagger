"""Audit real-model trace, numerical evidence and isolation of input data."""

import ast
import json
import math
from pathlib import Path

import numpy as np

from src.cli import load_model
from src.decoder_evidence import decimal_trace, exhaustive_check, path_product
from src.viterbi import decode_detailed, prepare_model


ROOT=Path(__file__).resolve().parents[1]


def test_full_31_tag_example_matches_two_independent_oracles():
    model=prepare_model(load_model(str(ROOT/'model')))
    words=['የሚበልጡ','መራጮች','ተመዝግበዋል','።']
    result=decode_detailed(words,model,include_trace=True)
    _,bp,logs=decimal_trace(words,model)
    np.testing.assert_allclose(result.scores,logs,rtol=0,atol=1e-11)
    np.testing.assert_array_equal(result.backpointers,bp)
    all_paths=exhaustive_check(words,model)
    assert all_paths['paths_enumerated']==31**4
    assert all_paths['best_tags']==list(result.tags)
    assert math.isclose(all_paths['best_log_score'],result.log_score,abs_tol=1e-11)


def test_saved_underflow_reproduces_with_actual_positive_factors():
    model=prepare_model(load_model(str(ROOT/'model')))
    saved=json.loads((ROOT/'results/decoder/underflow_input.json').read_text())
    result,factors,raw,first_zero=path_product(saved['words'],model)
    assert raw==0.0 and math.isfinite(result.log_score)
    assert all(row[-1]>0 for row in factors)
    assert first_zero==saved['first_zero_factor_1based']
    assert result.log_score==saved['log_score']


def test_deliverable_generator_does_not_read_held_out_split_or_import_taggers():
    code=(ROOT/'src/decoder_evidence.py').read_text()
    assert 'test.jsonl' not in code
    for path in ['src/viterbi.py','src/hmm_model.py','src/decoder_evidence.py']:
        tree=ast.parse((ROOT/path).read_text())
        imports=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import): imports.extend(alias.name for alias in node.names)
            if isinstance(node,ast.ImportFrom) and node.module: imports.append(node.module)
        assert not {'nltk','hmmlearn','spacy'} & {name.split('.')[0] for name in imports}


def test_saved_trace_covers_every_state_and_predecessor():
    import csv
    base=ROOT/'results/decoder/trace'
    with (base/'recursion_candidates.csv').open() as handle: rows=list(csv.DictReader(handle))
    assert len(rows)==3*31*31
    assert sum(row['chosen']=='True' for row in rows)==3*31
    assert {row['position'] for row in rows}=={'2','3','4'}
    for name in ['scores.csv','backpointers.csv','pi.csv','B_used.csv','A.csv','initialisation.csv']:
        with (base/name).open() as handle: assert len(list(csv.DictReader(handle)))==31
