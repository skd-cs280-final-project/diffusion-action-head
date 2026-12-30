import io, csv, json, hashlib, re, subprocess as sp, collections as co, math
A='b41d4af81900819412efe64fcb4d6c96bbf9869f'
C='78e9a7658cf93411294edcc1761191e5ec5b6d8e'
M='1baaaa55127588ce873a7fd9aac18208a3021654'
def git(*args):return sp.check_output(['git','--no-lazy-fetch',*args])
rev='84b599378e592bacb7ef8f0fefbef9f89679e4d4'
def raw(p,r=A):return git('show',rev+':'+p)
def f(p,r=A):return raw(p,r).decode('utf-8-sig')
a='results/member-a/'
b='results/member-b/'
c='results/member-c/'
v=c+'analysis/figures/V03-ABC/'
def table(p,r=A):return list(csv.DictReader(io.StringIO(f(p,r))))
from pathlib import Path
out=Path(__file__).resolve().parent
fig=out/'analysis/figures'
fig.mkdir(exist_ok=True,parents=True)
ae=table(a+'episodes.csv');ar=table(a+'closed-loop-results.csv');br=table(b+'closed-loop-results.csv')
ad=json.loads(f('configs/course/assignments/a.json'))
def yes(x):return int(x in ['True','true','1'])
ce=table(c+'tables/episodes.csv',C)
v3=table(v+'V03.csv',C)
missing=table(v+'V03-missing.csv',C)
assert len(ce)==5005 and len(v3)==10 and len(missing)==2
assert len(set((r['model_id'],r['category'],r['scene'],r['trajectory_uuid']) for r in ce))==5005
assert all(i['owner']=='B' and i['trajectory_uuid'] in f(b+'README.md',C) and i['missing']=='1' for i in missing)
assert {(i['model'],i['difficulty'],i['scene']) for i in missing}=={('M2','hard','TropicalIsland'),('M4','easy','ModularPark')}
assert len({(r['model_id'],r['difficulty']) for r in v3})==10
for row in v3:
    m,d=row['model_id'],row['difficulty']
    aa=[x for x in ae if x['model_id']==m and x['reference_difficulty']==d]
    cc=[x for x in ce if x['model_id']==m and x['reference_difficulty']==d]
    bb=[x for x in br if x['model_id']==m and int(x[d+'_n'])]
    bn=sum(int(x[d+'_n']) for x in bb)
    n=len(aa)+len(cc)+bn
    assert n==int(row['n']) and int(row['A_n'])==len(aa) and int(row['C_n'])==len(cc) and int(row['B_n'])==bn
    success=sum(yes(x['success']) for x in aa+cc)+sum(round(float(x[d+'_SR_pct'])*int(x[d+'_n'])/100) for x in bb)
    spl=(sum(float(x['spl_percent']) for x in aa+cc)+sum(float(x[d+'_SPL_pct'])*int(x[d+'_n']) for x in bb))/n
    assert success==int(row['success_count']) and abs(success/n*100-float(row['SR_pct']))<1e-7
    assert abs(spl-float(row['SPL_pct']))<1e-7,(m,d,spl,row['SPL_pct'])
    assert int(row['planned'])-n==int(row['missing'])==sum(x['model_id']==m and x['difficulty']==d for x in missing)
    print(m,d,n,success,round(spl,4))
assert sum(int(x['n']) for x in v3)==15023 and sum(int(x['planned']) for x in v3)==15025
print('V03 ok')
models=[x['model_id'] for x in ar[:5]]
def save(rows,name):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
    writer.writeheader();writer.writerows(rows)
    outputs[name]=stream.getvalue().encode('utf-8-sig')
outputs={}
assert len(models)==5 and len(set(models))==5
cases=[]
for t in ad['tasks']:
    items=[e for e in ae if e['category']+'/'+e['scene']==t['task_id']]
    for status in [1,0]:
        candidates=sorted(e['trajectory_uuid'] for e in items if e['model_id']==models[1] and yes(e['success'])==status)
        if not candidates:print('empty class',t['task_id'],status);continue
        subset=[e for e in items if e['trajectory_uuid']==candidates[0]]
        assert len(subset)==5
        for x in sorted(subset,key=lambda e:models.index(e['model_id'])):
            cases.append(dict(M1_case='success' if status else 'failure',**{k:x[k] for k in ['category','scene','trajectory_uuid','model_id','success','oracle_success_including_success','reference_difficulty','spl_percent','ne_m','start_warning','start_collision','resumed','accepted_attempt_id','run_id','accepted_result_dir','console_log']}))
print('cases',len(cases))
save(cases,'A-case-index.csv')
rows=[]
for cat in ['all','seen_valset','unseen_object_valset','unseen_map_valset']:
    for m in models:
        e=[x for x in ae+ce if x['model_id']==m and (cat=='all' or x['category']==cat)]
        bs=[x for x in br if x['model_id']==m and (cat=='all' or x['split']==cat)]
        n=len(e)+sum(int(x['completed']) for x in bs)
        missing_n=sum(int(x['missing']) for x in bs)
        data=dict(split=cat,model_id=m,n=n,missing=missing_n)
        for flag,field in [('success','SR_pct'),('oracle_success_including_success','OSR_pct')]:
            cnt=sum(yes(x[flag]) for x in e)+sum(round(float(x['full_'+field])*int(x['full_n'])/100) for x in bs)
            data[flag+'_count']=cnt
            data[field]=round(100*cnt/n,6)
        for flag,field in [('spl_percent','SPL_pct'),('ne_m','NE_m')]:
            data[field+'_approx']=round((sum(float(x[flag]) for x in e)+sum(float(x['full_'+field])*int(x['full_n']) for x in bs))/n,6)
        assert data['oracle_success_including_success_count']>=data['success_count']
        rows.append(data)
assert sum(x['n'] for x in rows[:5])==sum(x['n'] for x in rows[5:])==15023
for row in rows[:5]:
    assert row['success_count']==sum(int(x['success_count']) for x in v3 if x['model_id']==row['model_id'])
save(rows,'V01-source-partial.csv')
print(rows[:1])

assert len(cases)==60
idx=[x for x in cases if x['scene']=='NYCEnvironmentMegapa' and x['category']=='seen_valset']
assert len(idx)==10
save(idx,'V06-selected.csv')
save(ar,'A-scenes.csv')
offline={}
points=[]
for owner,path in [('A','docs/team/member-a/offline-eight-checkpoints/a-offline-full-metrics.csv'),('C',c+'offline/offline.csv')]:
    for x in table(path):
        assert int(x['num_samples'])==41176 and int(x['seed'])==42 and int(x['num_inference_steps'])==10
        offline[int(x['checkpoint_step'])]=(owner,x)
for step in list(range(0,23001,1000))+[23080]:
    owner,x=offline.get(step,('B',{}))
    points.append(dict(step=step,owner=owner,status='available' if x else 'missing',model_id=x.get('model_id',f'joint_step_{step:06}'),noise_mse=x.get('noise_mse',''),action_mse=x.get('normalized_continuous_mse',''),land_f1_pct=100*float(x['land.f1']) if x else '',n=x.get('num_samples','')))
assert len(offline)==17 and len(points)==25
save(points,'V04-partial.csv')
src=[]
for who in 'abc':
    ass=json.loads(f('configs/course/assignments/'+who+'.json'))
    tbl=table('results/member-'+who+'/closed-loop-results.csv')
    for x in ass['runs']:
        sub,=[z for z in tbl if z['model_id']==x['model_id'] and z['split']+'/'+z['scene']==x['task_id']]
        assert int(sub['completed'])+int(sub['missing'])==x['expected_episodes']
        src.append(dict(owner=who.upper(),run_id=x['run_id'],model_id=x['model_id'],task=x['task_id'],n=sub['completed'],missing=sub['missing']))
assert len(src)==110
save(src,'V01-runs.csv')
for name,payload in outputs.items():(fig/name).write_bytes(payload)
print('tables',list(outputs))
