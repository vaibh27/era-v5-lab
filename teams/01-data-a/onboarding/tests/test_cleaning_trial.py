import importlib.util
import types
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]

def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name+'.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

ct = load('cleaning_trial')
ri = load('reconcile_inventory')


def fake_cleaner():
    def shared():
        return lambda d: ('fix',d['text'].replace('BAD','OK')) if 'BAD' in d['text'] else ('keep',d['text'])
    def mega():
        return lambda d: ('drop',d['text']) if 'DROP' in d['text'] else ('keep',d['text'])
    def fine():
        return lambda d: ('keep',d['text'])
    def f1():
        probe, span = ct.synthetic_f1_input()
        target = probe[span['start']:span['end']]
        return lambda d: ('fix',d['text'].replace(target,'<EMAIL>')) if target in d['text'] else ('keep',d['text'])
    ids = {shared:'S',mega:'M',fine:'F',f1:'f1_rule.py'}
    m = types.SimpleNamespace(_FAMILY={ct.MEGA:'math',ct.FINE:'math'}, _PIPELINES={'math':(shared,mega,fine)},
                              _shared_f1_rule=f1,_ID=ids,SCOPE={'S':{ct.MEGA,ct.FINE},'M':{ct.MEGA},'F':{ct.FINE},'f1_rule.py':{ct.MEGA,ct.FINE}})
    def clean(d):
        if d['pack_id'] not in m._FAMILY: return 'keep',d['text']
        ref=d['pack_id']; return ct.run_rules(m,d,ref,[f for f in (shared,mega,fine,f1) if ref in m.SCOPE[ids[f]]])
    m.clean=clean
    return m


def doc(i,text):
    return dict(doc_id=str(i),pack_id=ct.PACK,lang_label='en',text=text)


def test_comparison_and_gold():
    docs=[doc(0,'BAD'),doc(1,'DROP'),doc(2,'keep')]
    r=ct.trial(fake_cleaner(),docs,{'0','1','2'})
    assert r['profiles']['shared']['actions']=={'fix':1,'keep':2,'drop':0}
    assert r['profiles']['megamath']['actions']=={'fix':1,'drop':1,'keep':1}
    assert r['profiles']['megamath']['gold_harm_status']=='FAIL'
    assert r['profiles']['shared']['gold_harm_status']=='PASS'
    assert r['profiles']['megamath']['gold_per_rule_changed']=={'S':1,'M':1,'f1_rule.py':0}
    assert r['profiles']['megamath']['reference_equivalence_mismatches']==0
    assert r['candidate_dispatch_changes']==0 and docs[0]['pack_id']==ct.PACK
    assert r['synthetic_f1_probe'][ct.MEGA]['email_placeholder_present']
    assert r['synthetic_f1_probe'][ct.MEGA]['synthetic_address_removed_or_dropped']
    assert r['synthetic_f1_probe'][ct.MEGA]['span'] == {'type': 'EMAIL', 'start': 47, 'end': 74}
    assert not r['production_ready']


def test_no_gold_not_testable():
    assert ct.trial(fake_cleaner(),[doc(0,'keep')])['profiles']['shared']['gold_harm_status']=='NOT_TESTABLE'


@pytest.mark.parametrize('docs,gold', [([doc(0,'a'),doc(0,'b')],set()),([doc(0,'a')],{'missing'}),([doc(0,'cafe\u0301')],set())])
def test_invalid_inputs(docs,gold):
    with pytest.raises(ct.TrialError): ct.trial(fake_cleaner(),docs,gold)


def test_flags():
    f=ct.flags('x²\\alpha\u200d\u200c','x2alpha')
    assert f['compatibility_character_loss'] and f['latex_backslash_count_changed'] and f['zwj_count_changed'] and f['zwnj_count_changed']


def test_pin_refusal(tmp_path):
    p=tmp_path/'clean.py';p.write_text('raise RuntimeError("must not execute")')
    with pytest.raises(ct.TrialError,match='hash mismatch'):ct.load_cleaner(p)


def test_gold_two_readers(tmp_path):
    p=tmp_path/'gold.csv';p.write_text('doc_id,reader_1,reader_2\n1,a,a\n')
    with pytest.raises(ct.TrialError):ct.gold_ids(p)
    p.write_text('doc_id,reader_1,reader_2\n1,a,b\n')
    assert ct.gold_ids(p)=={'1'}


def test_inventory_revision_reconciliation():
    raw=('part,dataset,hub_id,hub_paths,revision,in_38,licence,licence_source,access,overlaps_with,generator,counted,count_reason,text_source,notes,blocked\n'
         'math,OWM,open-web-math/open-web-math,data,other,new,odc-by,card,open,MegaMath,,no,overlap,footer,,\n').encode()
    r=ri.reconcile(raw,ri.blob_sha(raw),1)[0]
    assert r['actual_pilot_revision']==ri.PILOT_REV and r['inventory_revision']=='other'
    assert r['b2_status']=='pilot_converted_revision_reconciliation_pending'
    assert 'overlap review' in r['gates']
    with pytest.raises(ValueError,match='git blob'):ri.reconcile(raw)


def test_repo_cleaner_profiles():
    path = ROOT.parent / 'spec_v1_1/clean.py'
    if not path.is_file():
        pytest.skip('repository cleaner not available in packaging checkout')
    cleaner = ct.load_cleaner(path)
    assert {k: len(v[1]) for k,v in ct.profiles(cleaner).items()} == {'shared':13,'megamath':15,'finemath':20}
    r = ct.trial(cleaner, [doc(0, 'In this example x² + y² = z². The proof follows by algebra.')])
    assert r['candidate_dispatch_changes'] == 0
    assert all(v['reference_equivalence_mismatches'] == 0 for v in r['profiles'].values())
