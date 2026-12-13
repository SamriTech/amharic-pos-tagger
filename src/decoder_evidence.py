"""Reproduce Task 3 evidence using the team's saved, full-tagset WIC model.

Run: python3 -m src.decoder_evidence
Only training/validation records and non-corpus demonstration text are read.
This module does not train a model, select hyperparameters, or evaluate held-out data.
"""

import argparse
import csv
from decimal import Decimal, localcontext
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import platform

import numpy as np

from src.cli import load_model
from src.tokenize import tokenize_sentence
from src.viterbi import decode, decode_detailed, prepare_model


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, header, rows, delimiter=','):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow(header)
        writer.writerows(rows)


def read_sentences(path):
    with Path(path).open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        if not row['words'] or len(row['words']) != len(row['tags']):
            raise ValueError(f"Unaligned input sentence: {row.get('sentence_id')}")
    return rows


def decimal_trace(words, model):
    """Independent high-precision probability arithmetic (not logarithmic DP).

    The full input tables and winning predecessor calculations are exported for
    human verification. This is a computational cross-check, not a claimed human sign-off.
    """
    t_count = len(model.tags)
    ids = [model.word_index(w) for w in words]
    with localcontext() as ctx:
        ctx.prec = 80
        D = lambda x: Decimal.from_float(float(x))
        a = [[D(x) for x in row] for row in model.A]
        b = [[D(model.B[t,w]) for w in ids] for t in range(t_count)]
        values = [[D(model.pi[t])*b[t][0] for t in range(t_count)]]
        pointers = [[-1]*t_count]
        for i in range(1,len(words)):
            row, predecessors = [], []
            for t in range(t_count):
                candidates = [values[i-1][u]*a[u][t]*b[t][i] for u in range(t_count)]
                best = max(range(t_count), key=candidates.__getitem__)
                row.append(candidates[best]); predecessors.append(best)
            values.append(row); pointers.append(predecessors)
        logs = np.array([[float(x.ln()) for x in row] for row in values])
        return values, np.array(pointers), logs


def exhaustive_check(words, model):
    """Enumerate every complete short-sentence path without a DP recurrence."""
    if len(words) > 4:
        raise ValueError('Exhaustive enumeration is limited to at most four tokens')
    pi, A, B = model.pi.tolist(), model.A.tolist(), model.B.tolist()
    obs = [model.word_index(w) for w in words]
    best_probability, best_path, count = -1., None, 0
    for path in product(range(len(model.tags)), repeat=len(words)):
        probability = pi[path[0]]*B[path[0]][obs[0]]
        for i in range(1,len(words)):
            probability *= A[path[i-1]][path[i]]*B[path[i]][obs[i]]
        count += 1
        if probability > best_probability:
            best_probability, best_path = probability, path
    return {'paths_enumerated': count, 'best_probability': best_probability,
            'best_log_score': math.log(best_probability),
            'best_tags': [model.tags[t] for t in best_path]}


def path_product(words, model):
    result = decode_detailed(words, model)
    factors = [(1, 'initial', model.tags[result.tag_indices[0]], float(model.pi[result.tag_indices[0]]))]
    for i,t in enumerate(result.tag_indices):
        if i:
            factors.append((i+1, 'transition', model.tags[result.tag_indices[i-1]]+' -> '+model.tags[t],
                            float(model.A[result.tag_indices[i-1],t])))
        factors.append((i+1,'emission',words[i]+' / '+model.tags[t],float(model.B[t,result.word_indices[i]])))
    value = np.float64(1)
    first_zero = None
    with np.errstate(under='ignore'):
        for index, (_,_,_,probability) in enumerate(factors,1):
            if probability <= 0:
                raise AssertionError('Numerical underflow requires strictly positive factors')
            value *= probability
            if value == 0 and first_zero is None: first_zero=index
    log_sum = math.fsum(math.log(row[3]) for row in factors)
    np.testing.assert_allclose(result.log_score,log_sum,atol=1e-9,rtol=0)
    return result,factors,float(value),first_zero


def generate_underflow(validation, model, out):
    # Prefer a real validation sentence if one of the ten longest actually underflows.
    # Otherwise create a labelled long stress sentence; never fabricate a raw zero.
    candidates = sorted(validation,key=lambda s:(-len(s['words']),s['sentence_id']))[:10]
    selected = None
    for source in candidates:
        result,factors,raw,zero = path_product(source['words'],model)
        if raw == 0:
            selected=(source,source['words'],'unchanged WIC validation sentence',1,result,factors,raw,zero)
            break
    if selected is None:
        source=candidates[0]
        body=list(source['words'])
        if body[-1] in ('።','!','?','.'): body=body[:-1]
        for repeat in range(2,11):
            words=[]
            for i in range(repeat):
                if i: words.append('እና')
                words.extend(body)
            words.append('።')
            result,factors,raw,zero=path_product(words,model)
            if raw == 0:
                selected=(source,words,'synthetic long stress sentence built from validation tokens; not a natural corpus record',repeat,result,factors,raw,zero)
                break
    if selected is None: raise AssertionError('No actual underflow observed')
    source,words,kind,repeat,result,factors,raw,zero=selected
    summary={'source_split':'validation','source_sentence_id':source['sentence_id'],
             'input_kind':kind,'body_repetitions':repeat,'token_count':len(words),
             'factor_count':len(factors),'raw_float64_product':raw,'log_score':result.log_score,
             'first_zero_factor_1based':zero,'all_factors_positive':True}
    write_json(out/'decoder/underflow.json',summary)
    write_json(out/'decoder/underflow_input.json',{'words':words,**summary})
    write_csv(out/'decoder/underflow_factors.csv',['factor','position','kind','event','probability'],
              [(i+1,*row) for i,row in enumerate(factors)])
    write_csv(out/'decoder/underflow_path.tsv',['position','word','tag','unknown'],
              [(i+1,w,result.tags[i],result.unknown_mask[i]) for i,w in enumerate(words)],'\t')
    (out/'underflow_demo.txt').write_text(
        'TRAINED WIC MODEL — NUMERICAL STABILITY DEMONSTRATION\n'
        f"Input: {kind}\nSource: validation / {source['sentence_id']}\n"
        f'Tokens: {len(words)}; positive factors: {len(factors)}\n'
        f'Raw float64 product: {raw}\nLog-space score: {result.log_score:.15f}\n'
        f'First zero at factor: {zero}\n'
        'The product was multiplied factor by factor; it is not exp(log_score) or a hard-coded zero.\n'
        'No zero-probability event is involved. The same factors independently reproduce the log score.\n'
        'The assignment illustration (1e-5)^40 = 1e-200 does not itself underflow float64.\n'
        'This input is a numerical test, not the held-out WIC evaluation set.\n'
        'See decoder/underflow_input.json, underflow_factors.csv and underflow_path.tsv.\n',encoding='utf-8')
    return summary


def generate_trace(record, model, out):
    trace_dir=out/'decoder/trace'; trace_dir.mkdir(parents=True,exist_ok=True)
    words=record['words']; result=decode_detailed(words,model,include_trace=True)
    raw,pointers,oracle_logs=decimal_trace(words,model)
    np.testing.assert_allclose(result.scores,oracle_logs,atol=1e-11,rtol=0)
    if not np.array_equal(pointers,result.backpointers):
        raise AssertionError('High-precision backpointers differ: inspect ties before publishing')
    exhaustive=exhaustive_check(words,model)
    np.testing.assert_allclose(result.log_score,exhaustive['best_log_score'],atol=1e-11,rtol=0)
    assert list(result.tags)==exhaustive['best_tags']
    write_json(trace_dir/'exhaustive_check.json',exhaustive)
    write_csv(trace_dir/'pi.csv',['tag','pi','log_pi'],
              [(t,model.pi[i],math.log(model.pi[i])) for i,t in enumerate(model.tags)])
    write_csv(trace_dir/'A.csv',['previous_tag',*model.tags],
              [(t,*model.A[i]) for i,t in enumerate(model.tags)])
    write_csv(trace_dir/'B_used.csv',['tag',*words],
              [(t,*[model.B[i,j] for j in result.word_indices]) for i,t in enumerate(model.tags)])
    write_csv(trace_dir/'initialisation.csv',['tag','pi','B_first_word','log_pi','log_B','V1'],
              [(t,model.pi[i],model.B[i,result.word_indices[0]],math.log(model.pi[i]),
                math.log(model.B[i,result.word_indices[0]]),result.scores[0,i]) for i,t in enumerate(model.tags)])
    write_csv(trace_dir/'scores.csv',['tag',*[f'V{i+1}: {w}' for i,w in enumerate(words)]],
              [(t,*result.scores[:,i]) for i,t in enumerate(model.tags)])
    write_csv(trace_dir/'backpointers.csv',['tag',*[f'bp{i+1}: {w}' for i,w in enumerate(words)]],
              [(t,*['START' if x<0 else model.tags[x] for x in result.backpointers[:,i]]) for i,t in enumerate(model.tags)])
    write_csv(trace_dir/'decimal_joint_scores.csv',['tag',*[f'position_{i+1}' for i in range(len(words))]],
              [(t,*[str(row[i]) for row in raw]) for i,t in enumerate(model.tags)])
    log_pi,log_A,log_B=model.log_parameters()
    rows=[]; winners=[]
    for i in range(1,len(words)):
        for t,tag in enumerate(model.tags):
            prev=int(result.backpointers[i,t])
            for u,utag in enumerate(model.tags):
                score=result.scores[i-1,u]+log_A[u,t]+log_B[t,result.word_indices[i]]
                rows.append((i+1,words[i],tag,utag,result.scores[i-1,u],model.A[u,t],log_A[u,t],
                             model.B[t,result.word_indices[i]],log_B[t,result.word_indices[i]],score,u==prev))
            winners.append((i+1,words[i],tag,model.tags[prev],str(raw[i-1][prev]),model.A[prev,t],
                            model.B[t,result.word_indices[i]],str(raw[i][t]),result.scores[i,t]))
    write_csv(trace_dir/'recursion_candidates.csv',
              ['position','word','tag','previous_tag','previous_log_score','A','log_A','B','log_B','candidate','chosen'],rows)
    write_csv(trace_dir/'recursion_winners.csv',
              ['position','word','tag','predecessor','previous_joint','A','B','joint_maximum','log_maximum'],winners)
    write_csv(trace_dir/'backtrack.csv',['position','word','selected_tag','previous_tag'],
              [(i+1,words[i],result.tags[i],'START' if i==0 else result.tags[i-1]) for i in reversed(range(len(words)))])
    summary={'source_split':'train','source_sentence_id':record['sentence_id'],'article_id':record['article_id'],
             'words':words,'gold_tags_for_context_only':record['tags'],'predicted_tags':list(result.tags),
             'unknown_mask':list(result.unknown_mask),'tag_count':len(model.tags),
             'log_score':result.log_score,'joint_probability':math.exp(result.log_score),
             'decimal_scores_and_backpointers_match':True,'exhaustive_check':exhaustive,
             'interpretation':'Illustration from training data; not an accuracy experiment or human peer approval.'}
    write_json(trace_dir/'summary.json',summary)
    lines=['PERSON 3 — TRAINED 31-TAG VITERBI WORKED EXAMPLE',
           f"Source: training sentence {record['sentence_id']} (not evaluation)",
           'Words: '+' | '.join(words), 'Tag order: '+', '.join(model.tags),
           'All 31 tags participate at every step. No reduced-state model is used.',
           'Natural-log computations; tables retain 17 significant digits.', '',
           '1. PARAMETER TABLES',
           'Full pi: decoder/trace/pi.csv; full 31x31 A: decoder/trace/A.csv;',
           'all B(t,w) values used: decoder/trace/B_used.csv.',
           '', '2. INITIALISATION: V1(t)=ln pi(t)+ln B(t,w1)',
           'tag\tpi\tB(w1)\tV1']
    lines += [f'{tag}\t{model.pi[t]:.17g}\t{model.B[t,result.word_indices[0]]:.17g}\t{result.scores[0,t]:.17g}'
              for t,tag in enumerate(model.tags)]
    for pos in range(1,len(words)):
        lines += ['',f'3.{pos} RECURSION for word {pos+1}: {words[pos]}',
                  'For EVERY tag: max over all 31 previous states, then add log emission.',
                  'tag\tbest predecessor\tprevious log score\tlog A\tlog B\tnew V']
        for t,tag in enumerate(model.tags):
            u=result.backpointers[pos,t]
            lines.append(f'{tag}\t{model.tags[u]}\t{result.scores[pos-1,u]:.17g}\t{log_A[u,t]:.17g}\t{log_B[t,result.word_indices[pos]]:.17g}\t{result.scores[pos,t]:.17g}')
    lines += ['', '4. BACKPOINTER MATRIX (START=-1)', '\t'.join(['tag',*words])]
    for t,tag in enumerate(model.tags):
        lines.append('\t'.join([tag,*['START' if x<0 else model.tags[x] for x in result.backpointers[:,t]]]))
    lines += ['',f'5. FINAL ARGMAX: {result.tags[-1]} with log score {result.log_score:.17g}',
              '6. BACKTRACK (last position to first):']
    lines += [f'position {i+1}: {words[i]}/{result.tags[i]}' for i in reversed(range(len(words)))]
    lines += ['Output: '+' '.join(w+'/'+t for w,t in zip(words,result.tags)),
              f'Joint probability: {math.exp(result.log_score):.17g}',
              '7. CROSS-CHECKS: 80-digit Decimal probability recurrence matches every score/backpointer;',
              f"all {exhaustive['paths_enumerated']:,} complete paths independently enumerated; best sequence/score match.",
              'These are automated numerical checks. Person 2 still supplies independent human review.',
              'Full losing and winning candidates: decoder/trace/recursion_candidates.csv.',
              'Time O(n|T|^2); DP/backpointer memory O(n|T|), excluding saved parameters.', '']
    (out/'viterbi_trace.txt').write_text('\n'.join(lines),encoding='utf-8')
    return summary


def generate_examples(demo_path, model, out):
    sentences=[line.strip() for line in Path(demo_path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(sentences)<3: raise ValueError('At least three demo sentences are required')
    records=[]
    for i,sentence in enumerate(sentences,1):
        words=tokenize_sentence(sentence)
        result=decode_detailed(words,model)
        records.append({'sentence_id':f'DEMO{i:02}','source':'Person 1 demo_sentences.txt',
                        'sentence':sentence,'words':words,'predicted_tags':list(result.tags),
                        'unknown_mask':list(result.unknown_mask),'log_score':result.log_score})
    if not any(any(r['unknown_mask']) for r in records):
        raise AssertionError('Demonstrations must contain at least one real unknown word')
    write_json(out/'decoder/examples.json',records)
    write_csv(out/'viterbi_samples.tsv',['sentence_id','token_index','word','predicted_tag','status','log_score'],
              [(r['sentence_id'],i+1,w,r['predicted_tags'][i],'<UNK>' if r['unknown_mask'][i] else 'KNOWN',r['log_score'])
               for r in records for i,w in enumerate(r['words'])],'\t')
    return records


def verify_validation(validation, team_model, metadata, out):
    from src.train import _fallback_viterbi_decode, score_validation
    # Compare all validation sentences to the exact fallback that selected P2's model.
    differences=[]
    for row in validation:
        actual,score=decode(row['words'],team_model)
        expected,expected_score=_fallback_viterbi_decode(row['words'],team_model)
        if actual!=expected or not math.isclose(score,expected_score,abs_tol=1e-10,rel_tol=0):
            differences.append(row['sentence_id'])
    if differences: raise AssertionError(f'Fallback differences: {differences[:5]}')
    metrics=score_validation(validation,team_model,decode)
    np.testing.assert_allclose(metrics['val_accuracy'],metadata['val_accuracy'],rtol=0,atol=1e-12)
    checks={'sentences_checked':len(validation),'fallback_prediction_differences':0,
            'fallback_score_differences':0,'metrics':metrics,'recorded_val_accuracy':metadata['val_accuracy']}
    write_json(out/'decoder/validation_integration.json',checks)
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,default=Path('model'))
    parser.add_argument('--train-path',type=Path,default=Path('data/processed/train.jsonl'))
    parser.add_argument('--validation-path',type=Path,default=Path('data/processed/validation.jsonl'))
    parser.add_argument('--demo-path',type=Path,default=Path('data/demo_sentences.txt'))
    parser.add_argument('--output-dir',type=Path,default=Path('results'))
    args=parser.parse_args()
    out=args.output_dir; (out/'decoder').mkdir(parents=True,exist_ok=True)
    metadata=json.loads((args.model_dir/'metadata.json').read_text(encoding='utf-8'))
    if metadata['decoder_source']!='src.viterbi.decode':
        raise ValueError('Run python3 -m src.train with the integrated decoder before final evidence generation')
    for path,key in [(args.train_path,'train_sha256'),(args.validation_path,'validation_sha256')]:
        if sha256(path)!=metadata[key]: raise ValueError(f'Input checksum does not match model: {path}')
    team_model=load_model(str(args.model_dir)); model=prepare_model(team_model)
    training=read_sentences(args.train_path); validation=read_sentences(args.validation_path)
    if {x['article_id'] for x in training}&{x['article_id'] for x in validation}:
        raise AssertionError('Training and validation share an article')
    expected_tags={t for row in training for t in row['tags']}
    if set(model.tags)!=expected_tags: raise AssertionError('Training tag inventory mismatch')
    # First qualifying sentence by saved corpus order: selection does not depend on correctness.
    example=next(row for row in training if 3<=len(row['words'])<=4)
    trace=generate_trace(example,model,out)
    examples=generate_examples(args.demo_path,model,out)
    underflow=generate_underflow(validation,model,out)
    checks=verify_validation(validation,team_model,metadata,out)
    source_files=['src/viterbi.py','src/hmm_model.py','src/decoder_evidence.py','src/cli.py','src/tokenize.py','src/train.py']
    freeze={'model_parameters_sha256':sha256(args.model_dir/'parameters.npz'),
            'model_metadata_sha256':sha256(args.model_dir/'metadata.json'),
            'train_sha256':metadata['train_sha256'],'validation_sha256':metadata['validation_sha256'],
            'alpha':metadata['alpha'],'k':metadata['k'],'seed':metadata['seed'],
            'decoder_source':metadata['decoder_source'],'tag_order':list(model.tags),
            'vocabulary_size':len(model.vocabulary),'unknown_index':model.unk_index,
            'source_sha256':{f:sha256(f) for f in source_files}}
    write_json(out/'decoder/model_freeze.json',freeze)
    summary={'status':'Task 3 trained-model implementation and evidence generated; human peer approval pending',
             'model':freeze,'trace':trace,'examples_count':len(examples),
             'examples_with_unknown':sum(any(r['unknown_mask']) for r in examples),
             'underflow':underflow,'validation':checks,'python':platform.python_version(),'numpy':np.__version__,
             'held_out_test_evaluation_performed':False,
             'pending_dependencies':['Person 2 independent review','Person 4 evaluation code for P3 review',
                                     'Person 5 frozen GPAC annotation batch','Final WIC/GPAC error cases from P4/P5']}
    write_json(out/'decoder/summary.json',summary)
    print(f'Trained model: {len(model.tags)} tags; alpha={metadata["alpha"]}; k={metadata["k"]}')
    print(f'Worked trace: {trace["source_sentence_id"]}; {trace["exhaustive_check"]["paths_enumerated"]:,} paths checked')
    print(f'Examples: {len(examples)}; examples with unknowns: {summary["examples_with_unknown"]}')
    print(f'Underflow: product={underflow["raw_float64_product"]}; log score={underflow["log_score"]}')
    print(f'Validation integration: {len(validation)} sentences; zero fallback differences')
    print('Viterbi evidence saved to',out.resolve())


if __name__=='__main__': main()
