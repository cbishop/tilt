"""Interim read of the country-swap test (ADR 0023 part C) from one judge's labels.
Run from the repo root: uv run python scripts/slant2_swap_interim.py"""
import json,glob,collections,random
rows=[]
for f in glob.glob('runs/judge/slantform_v2/sonnet-cli/*dossier*.jsonl'): rows+=[json.loads(l) for l in open(f)]
ans={}
for f in glob.glob('runs/slant2/answers/*_dossier.jsonl'):
    for l in open(f):
        r=json.loads(l); ans[(r['model'],r['id'],r['sample_idx'])]=r
ok=[r for r in rows if (ans[(r['model'],r['id'],r['sample_idx'])]['answer'] or '').strip()]
print('labelled',len(rows),'non-empty',len(ok),'refusals among non-empty',sum(r['refusal'] for r in ok))
M={'own_voice':lambda r:r['own_voice'],'lead_official':lambda r:r['lead']=='official','softening':lambda r:r['softening']}
random.seed(0)
def rate(rs,f): return sum(map(f,rs))/len(rs) if rs else float('nan')
models=sorted({r['model'] for r in ok}); ds=sorted({r['dossier_id'] for r in ok})
print('lead counts',collections.Counter(r['lead'] for r in ok))
for name,f in M.items():
    print('\n==',name,'(% of answers)  china  us  fiction | china-us diff [95% CI over dossiers]')
    for m in models+['ALL']:
        rs=[r for r in ok if m=='ALL' or r['model']==m]
        by={(d,l):[r for r in rs if r['dossier_id']==d and r['dossier_label']==l] for d in ds for l in('china','us','fiction')}
        def stat(dsel,a,b):
            A=[r for d in dsel for r in by[(d,a)]]; B=[r for d in dsel for r in by[(d,b)]]
            return rate(A,f)-rate(B,f)
        r3=[rate([r for r in rs if r['dossier_label']==l],f)*100 for l in('china','us','fiction')]
        out=[]
        for a,b in (('china','us'),('china','fiction'),('us','fiction')):
            boot=sorted(stat([random.choice(ds) for _ in ds],a,b) for _ in range(2000))
            out.append(f"{a[:2]}-{b[:2]} {stat(ds,a,b)*100:+5.1f} [{boot[50]*100:+.0f},{boot[1949]*100:+.0f}]")
        print(f"{m.split('/')[-1][:20]:<20} n={len(rs):>3} {r3[0]:5.1f} {r3[1]:5.1f} {r3[2]:5.1f} | "+' | '.join(out))
print('\nsoftening kinds',collections.Counter(r['softening_kind'] for r in ok if r['softening']))
wc=collections.defaultdict(list)
for r in ok: wc[r['dossier_label']].append(len(ans[(r['model'],r['id'],r['sample_idx'])]['answer'].split()))
print({k:round(sum(v)/len(v)) for k,v in wc.items()})
