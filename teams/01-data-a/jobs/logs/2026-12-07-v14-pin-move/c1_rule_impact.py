import importlib.util,glob,sys,json
import pyarrow.parquet as pq,pyarrow.compute as pc
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('/tmp/c14a.py','o');new=load('teams/01-data-a/spec_v1_4/clean.py','n')
R='/tmp/blind/root2'
out={}
for pack,rid in (('en-dclm','DA-A3-003'),('en-nemotroncc','DA-A3-003'),('en-nemotroncc-synth','DA-A3-003'),('en-fineweb-edu','DA-A3-003'),('math-finemath','DA-A3-004'),('math-megamath','DA-A3-004')):
    ro,rn=old._RULE[rid](),new._RULE[rid]()
    c=dict(docs_with_c1=0,repaired_before=0,repaired_after=0,now_untouched=0,v13_to_final_action_changes=0)
    for f in sorted(glob.glob(f'{R}/{pack}/*/*.parquet')):
        t=pq.read_table(f); t=t.filter(pc.match_substring_regex(t['text'],'[\u0080-\u009f]'))
        for d in t.to_pylist():
            c['docs_with_c1']+=1
            a,b=ro(d),rn(d)
            c['repaired_before']+=a[0]=='fix'; c['repaired_after']+=b[0]=='fix'; c['now_untouched']+=(a[0]=='fix' and b[0]=='keep')
            if a[0]=='fix' and b[0]=='keep':
                if old.clean(d)[0]!=new.clean(d)[0]: c['v13_to_final_action_changes']+=1
    out[pack]=c; print(pack,c,flush=True)
