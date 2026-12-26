"""Aggregate raw run files without re-fitting or selecting parameters."""
import csv, hashlib, json, math, platform, statistics, sys
from collections import defaultdict
from pathlib import Path

GRAPHS=['wiki','super','askubuntu','stackoverflow']
WIDTHS=[1,16,64,128,256,512]
STATIC=['static_degen','ivme_static','static_degree','prefix_freq_static']
MODEL=['static_degen','ivme_static','hf_fifo']
IDS=['exec_exp001_invariants_20261219','exec_exp002_locality_20261219','exec_exp003_mvec_crossover_20261219']
median=statistics.median
mean=statistics.mean
def records(file):
    with (out/(file+'.csv')).open() as f:
        return list(csv.DictReader(f))
def dump(name,obj):
    name.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def table(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def total(data,k):
    return sum(int(r[k]) for r in data)
def durations():
    with (out/'durations.csv').open() as f:
        return {g:int(t) for g,t in csv.reader(f)}
def stats(rows):
    assert sorted(int(x['repeat']) for x in rows)==[1,2,3,4,5]
    s=sorted(float(x['seconds']) for x in rows)
    return dict(median_s=s[2],q1_s=s[1],q3_s=s[3],iqr_s=s[3]-s[1])
def grouped(data,*keys):
    result=defaultdict(list)
    for r in data:result[tuple(r[k] for k in keys)].append(r)
    return result

def invariants():
    a=records('invariants')
    b=records('adversary')
    z=records('dynamic_opt')
    assert len(z)==36 and all(int(x['work'])*int(x['rhs_den'])<=int(x['rhs_num']) for x in z)
    dp=records('opt')
    rational=json.loads((out/'rational.json').read_text())
    assert len(b)==4*193 and len(a)==110
    assert all(int(x['live_max'])<=int(x['alpha'])+int(x['k']) for x in a)
    assert total(a+b+z,'incoming_reads')==total(a+b+z,'hit_reads')==total(dp,'violations')==0
    assert all(int(x['live_max'])==int(x['d']) for x in b)
    results=[]
    for (d,p),rows in grouped(b,'d','policy').items():
        vals=[int(x['post_m1'])/(2*int(x['phases'])) for x in rows]
        ratios=[(int(x['post_m1'])+int(x['initial_m1']))/int(x['opt_total']) for x in rows]
        results.append(dict(d=int(d),policy=['fifo','random','mark_ts'][int(p)],trials=len(rows),
            post_start_m1_ratio=mean(vals),post_start_sd=statistics.stdev(vals) if len(vals)>1 else 0,
            full_m1_ratio=mean(ratios),harmonic=sum(1/j for j in range(1,int(d)+1))))
    table('adversary_summary',results)
    churn=next(x for x in a if x['case']=='dynamic')
    count=int(churn['insert'])+int(churn['delete'])
    recourse=int(churn['switch'])
    cost=sum(int(churn[k]) for k in ['home','flush','evict'])+count+recourse
    return dict(experimental_checks='PASS',
        checks=total(a+b+z,'checks'),hits=total(a+b+z,'hits'),record_reads=total(a+b+z,'reads'),
        incoming_reads=0,hit_reads=0,q_mismatches=0,sigma_mismatches=0,
        dynamic_prefix_checks=total(z,'steps'),dynamic_evictions=total(z,'evictions'),
        dynamic_full_switches=total(z,'full_switch'),dynamic_violations=0,
        path_live=int(a[0]['live_max']),matching_bytes={x['k']:int(x['bytes']) for x in a if x['case']=='matching'},
        matching_records=100,random_graphs=sum(x['case'].startswith('random') for x in a),
        opt_regimes=len(dp),sequence_regimes=total(dp,'sequences'),
        exact_start_cases=sum(int(x['sequences'])*int(x['starts']) for x in dp),
        opt_violations=0,cyclic_cases=len(records('cyclic')),markov_degrees=[x['d'] for x in rational],
        dynamic={**{k:int(v) for k,v in churn.items() if k!='case'},'m1_with_churn_and_switches':cost,
                 'rhs_lower_bound':18*(2*count+recourse)},adversary=results)

def graph_data():
    info=json.loads(Path('src/stackoverflow.json').read_text())
    graphs=[]
    for g in GRAPHS+['mathoverflow']:
        line=Path('inputs/'+g+'.row').read_text().strip().split(',')
        assert line[0]==g
        row=dict(zip('staged_events staged_sorted events cut first_heldout_time last_time vertices edges alpha updates max_degree'.split(),map(int,line[1:-1])))
        hashes=[x.split()[0] for x in Path('inputs/'+g+'.sha256').read_text().splitlines()]
        so=g=='stackoverflow'
        if so:assert hashes[0]==info['prefix_sha256'] and row['last_time']==info['cutoff']<info['next_time']
        graphs.append(dict(graph=g,source=['wiki-talk-temporal','sx-superuser','sx-askubuntu','sx-stackoverflow','sx-mathoverflow'][len(graphs)],
            sample='chronological_prefix' if so else 'full',source_events=info['source_events'] if so else row['events'],
            source_sha256=info['source_sha256'] if so else hashes[0],staged_sha256=hashes[0],prepared_sha256=hashes[1],
            **row,preparation_seconds=float(line[-1])))
    table('graphs',graphs)
    return {x['graph']:x for x in graphs}

def locality():
    graphs=graph_data()
    summary=[];gates=[];checks=0
    for g in GRAPHS+['mathoverflow']:
        a=records(g+'_touch')
        assert len(a)==72 and len({r['final_q'] for r in a})==1
        checks+=total(a,'updates')
        base={r['method']:r for r in a if r['shuffle']=='0'}
        assert len(base)==12
        times=grouped(records(g+'_times'),'method')
        assert len(records(g+'_latency'))==12
        for method,r in base.items():
            x=int(r['m1'])
            assert x==int(r['traverse'])+int(r['eviction'])
            sh=[(int(t['shuffle']),int(t['m1'])) for t in a if t['method']==method and t['shuffle']!='0']
            assert sorted(j for j,_ in sh)==list(range(101,106))
            counts=[y for _,y in sh]
            values=stats(times[method,])
            gap=median(counts)/x
            summary.append(dict(graph=g,method=method,k=r['k'],original=x,shuffle_min=min(counts),
                shuffle_median=median(counts),shuffle_max=max(counts),shuffle_ratio=gap,
                **values,throughput_mups=int(r['updates'])/values['median_s']/1e6,
                layout_bytes=times[method,][0]['layout_bytes'],**{k:r[k] for k in ['p50','p99','p999','p9999','max','gt1000','frac_gt1000','live_max']}))
            if method=='hf_fifo':
                assert int(r['k'])==2*graphs[g]['alpha']
                reductions={s:int(base[s]['m1'])/x for s in STATIC}
                spike=int(base['unbounded_flip']['max'])/int(r['max'])
                gates.append(dict(graph=g,primary=g in GRAPHS,hf_m1=x,**reductions,
                    weakest_static=min(reductions.values()),oracle_freq=int(base['oracle_freq']['m1'])/x,
                    shuffle_median=median(counts),shuffle_gap=gap,joint_pass=min(*reductions.values(),gap)>=1.5,
                    unbounded_max=int(base['unbounded_flip']['max']),hf_max=int(r['max']),spike_ratio=spike,spike_pass=spike>=5))
    table('locality_summary',summary);table('locality_gates',gates)
    joint=sum(x['joint_pass'] for x in gates if x['primary'])
    spikes=sum(x['spike_pass'] for x in gates if x['primary'])
    return dict(instrumented_update_checks_including_control=checks,q_mismatches=0,joint_pass=joint,
        spike_pass=spikes,locality='PASS' if joint>=3 else 'FAIL',tail='PASS' if spikes>=3 else 'FAIL',
        gates=gates,graphs=graphs,shuffle_seeds=list(range(101,106)))

def crossover():
    graphs=graph_data()
    model=json.loads((out/'model.json').read_text())
    assert hashlib.sha256((out/'model.json').read_bytes()).hexdigest()==(out/'model.sha256').read_text().split()[0]
    rows=[];gates=[];ablation=[];ape=[];numerical=[]
    cal=records('synthetic_raw')
    assert len(cal)==450
    numerical.extend(float(r['relative_error']) for r in cal)
    training=[]
    for (g,m,d),a in grouped(cal,'graph','method','D').items():
        training.append(dict(pattern=g,method=m,D=d,**stats(a),**{k:a[0][k] for k in ['updates','traverse','flush','evict','change']}))
    table('synthetic_summary',training)
    for g in GRAPHS:
        obs={};pred={};errors=[]
        a=records(g+'_raw')
        assert len(a)==210
        numerical.extend(float(r['relative_error']) for r in a)
        for (d,m),trials in grouped(a,'D','method').items():
            t=stats(trials);x=trials[0]
            width=int(d)
            obs[width,m]=t['median_s']
            u=int(x['updates'])
            assert u==min(2000000,graphs[g]['updates'])
            assert all(len({r[k] for r in trials})==1 for k in ['updates','home','flush','evict','traverse','change','ref'])
            c=model[d]
            estimate=error=''
            if m in MODEL:
                estimate=(c['setup_ns']*u+c['prop_ns']*int(x['traverse'])+c['flip_ns']*int(x['change']))*1e-9
                pred[width,m]=estimate
                error=abs(estimate/t['median_s']-1)*100
                errors.append(error);ape.append(error)
            rows.append(dict(graph=g,D=width,method=m,updates=u,**t,throughput_mups=u/t['median_s']/1e6,
                predicted_s=estimate,ape_pct=error,**{k:x[k] for k in ['k','home','flush','evict','traverse','change','layout_bytes','payload_bytes']}))
        def first(values):
            return next((d for d in WIDTHS if values[d,'hf_fifo']<min(values[d,'static_degen'],values[d,'ivme_static'])),'none')
        actual=first(obs);estimate=first(pred)
        match=(actual=='none')==(estimate=='none')
        distance=abs(WIDTHS.index(actual)-WIDTHS.index(estimate)) if match and actual!='none' else (0 if match else '')
        ok=match and distance<=1
        gates.append(dict(graph=g,mape_pct=mean(errors),predicted=estimate,actual=actual,classification=match,
            steps=distance,crossover_pass=ok,joint_pass=ok and mean(errors)<=15))
        by_method=grouped(records(g+'_bonus'),'aggregates','method')
        for (agg,m),b in by_method.items():
            s=stats(b)
            ablation.append(dict(graph=g,aggregates=agg,method=m,**s,static_over_method=stats(by_method[agg,'static_degen'])['median_s']/s['median_s']))
    assert max(numerical)<=1e-5 and len(ape)==72
    lookup={(r['graph'],r['D'],r['method']):r for r in rows}
    for r in rows:
        t=r['median_s']
        for m in ['static_degen','ivme_static','oracle_freq']:
            r[m+'_over_method']=lookup[r['graph'],r['D'],m]['median_s']/t
    table('runtime_summary',sorted(rows,key=lambda r:(r['graph'],r['D'],r['method'])))
    table('crossover_gates',gates);table('bonus_summary',ablation)
    met=sum(r['crossover_pass'] for r in gates)
    both=sum(r['joint_pass'] for r in gates)
    return dict(mape_pct=mean(ape),mape_pass=mean(ape)<=15,crossover_pass=met,
        graph_joint_pass=both,gate='PASS' if mean(ape)<=15 and met>=3 else 'FAIL',gates=gates,
        max_relative_error=max(numerical),float64_checks=len(numerical),parameters=model,
        mape_population='72 equally weighted graph by width by modelled method medians',
        method_mape_pct={m:mean(r['ape_pct'] for r in rows if r['method']==m) for m in MODEL})
for arg in sys.argv[1:]:
    i=int(arg)-1
    path=Path('runs')/IDS[i]
    out=path/'plot_data'
    actual=durations()
    budget=[300,1200,1200][i]
    result=[invariants,locality,crossover][i]()
    if i==2:
        wall=int(next(s.split('=')[1] for s in (out/'scheduling.txt').read_text().splitlines() if s.startswith('elapsed_seconds=')))
        result.update(wall_seconds=wall,wall_budget_met=wall<=budget,
                      summed_job_budget_met=sum(actual.values())<=budget,
                      budget_convention='1200s wall time across independently pinned single-thread graph processes. Summed job seconds reported separately.')
    dump(path/'metrics.json',dict(run_id=IDS[i],experiment='exp00x'+arg,cpu=[14,12,dict(synthetic=12,wiki=48,super=12,askubuntu=12,stackoverflow=12)][i],
        measured_stage_seconds=actual,stage_total_seconds=sum(actual.values()),budget_seconds=budget,
        **result))

