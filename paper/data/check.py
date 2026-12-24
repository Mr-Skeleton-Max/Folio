"""Cross-check main table rows against the experiment snapshots."""
import csv
import hashlib
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parent
source = "\n".join(f.read_text() for f in (root.parent / "sections").glob("*.tex"))
source = re.sub(r"\\textbf\{([^}]+)\}", r"\1", source)
for line in (root / "SHA256SUMS").read_text().splitlines():
    expected, name = line.split()
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name


def rows(name, **filters):
    with (root / (name + ".csv")).open() as file:
        return [r for r in csv.DictReader(file) if all(r[k] == str(v) for k, v in filters.items())]


def get(name, **filters):
    (row,) = rows(name, **filters)
    return row


def check(label, fields):
    line = label + " & " + " & ".join(fields) + r"\\"
    assert " ".join(line.split()) in " ".join(source.split()), line
    print(line)


metrics = ['ppl', 'copy_8', 'copy_32', 'copy_64', 'many_3', 'many_4', 'many_5', 'update_2']
for arm, label in [('full12', 'Full attention'), ('late', 'Second reader only'),
                   ('double', 'Two readers, no direct residual'), ('identity', 'Folio-Mixed (two readers + residual)')]:
    values = [get('48_held', metric=m, reference='late')['ref'] if arm == 'late' else
              get('52_held', metric=m)[arm] for m in metrics]
    check(label, [f'{float(x):,.2f}' for x in values])
    panel = rows('52_copy64', arm=arm)
    assert sorted(int(x['book']) for x in panel) == list(range(64))
    assert all(int(x['n']) == 1024 and int(x['segments']) == 16 for x in panel)
    passage_pct = 100 * sum(int(x['exact']) for x in panel) / 1024
    if arm == 'late':  # 48_held reports four decimal places.
        assert f'{passage_pct:.4f}' == values[3]
    else:
        assert passage_pct == float(values[3])
    token_pct = 100 * sum(int(x['right']) for x in panel) / 65536
    if arm in ('identity','full12'):
        assert f'{token_pct:.2f}' + r'\%' in source
    print(f'Copy 64, {arm}: {token_pct:.2f}% tokens, {float(values[3]):.2f}% passages')
for arm, label in [('old', 'Folio-Mixed'), ('lm','Folio-LM'),
                   ('task',r'\quad + retrieval only'), ('joint',r'\quad + retrieval and LM (Joint-8k)')]:
    r=get('62_test',arm=arm)
    fields=[f"{float(r['ppl']):,.2f}"]+[f"{float(r[k])*100:.2f}" for k in
                                         ('exact8','exact32','exact64','many5','update')]
    pair=get('62_conditions',arm=arm,noise=-1)
    assert int(pair['groups']) == 2048
    assert float(r['update']) == int(pair['correct'])/2048
    check(label, fields[:5]+[f"{int(pair[k]):,}" for k in ('both_read','changes','correct')])
    if arm in ('task','joint'):
        assert int(pair['one_of_two'])/4096 > .99
        assert f"{int(pair['one_of_two']):,}" in source
for k in [8, 64, 128, 1024]:
    reset, continuous = [get('64_language', k=k, arm=a) for a in ('reset', 'long')]
    values = [continuous['books']] + [f'{float(x):.2f}' for x in
                                      (reset['ppl'], continuous['ppl'], continuous['ppl8'])]
    for kind in ['copy', 'many', 'update']:
        values.append(' / '.join(get('64_retrieval', arm=a, k=k, kind=kind)['exact']
                                 for a in ('reset', 'long')) if k < 1024 or kind == 'copy' else '---')
    check(f'{k}k' if k < 1024 else '1M', values)
a, b = [rows('60_training', arm=x) for x in ('u4', 'full12')]
assert len(a) == len(b) == 863
assert all(x[k] == y[k] for x, y in zip(a, b) for k in ('lr', 'digest', 'step', 'labels'))
for series in (a, b):
    last = series[-1]
    rate = int(last['step']) * 8192 / float(last['train_s'])
    assert f'{rate:,.0f}' in source
test = get('60_paired', panel='test', step=40960)
for key in ('u4', 'full12'):
    assert f"{float(test[key]):.2f}" in source
bench = json.loads((root / '47_metrics.json').read_text())['long']['lengths']['1048576']
io = bench['io'][1]
assert f"{(io['index_read']+io['kv_read'])*4/1536:.2f}" in source
lengths = json.loads((root / '47_metrics.json').read_text())['long']['lengths']
for k in (8,16,32,64,128,256,512,768,1024):
    d=lengths.get(str(k*1024))
    decode=['---']*4
    if d:
        io=d['io'][1]
        decode=[f"{(io['index_read']+io['kv_read'])/384:.2f}", f"{d['state'][1]['peak']/2**20:.2f}",
                f"{d['length'][1]:.2f}",str(d['exact'][1])]
    if d: check(f"{k}k" if k<1024 else "1M",decode)
assert len(rows("74_steps"))==28 and len(rows("74_paired"))==7
for k in [32,64,128,256,512,768,1024]:
    n=k*1024
    r=get("74_paired",tokens=n)
    prev=get("58_throughput",tokens=n)
    paired=rows("74_steps",n=n)
    assert [x["step"] for x in paired]==["0","1","2","3"]
    assert all(x["digest"]==x["folio_digest"] and x["tile"]=="8192" for x in paired)
    for prefix,arm in [("","full"),("folio_","folio")]:
        speed=3*n/sum(float(x[prefix+"secs"]) for x in paired[1:])
        peak=max(float(x[prefix+"peak"]) for x in paired)
        assert abs(speed-float(r[arm]))<1e-6 and abs(peak-float(r[arm+"_gib"]))<1e-6
    assert abs(float(r["folio"])-float(prev["tps"]))<1e-6
    assert abs(float(r["ratio"])-float(r["folio"])/float(r["full"]))<1e-6
    check("1M" if k==1024 else f"{k}k",[f"{float(r[key]):,.0f}" for key in ("full","folio")]+
        [f"{float(r[key]):.2f}" for key in ("ratio","full_gib","folio_gib")]+[f"{float(prev['history_gib']):.2f}"])
checks=rows("74_validation")
assert len(checks)==8 and min(float(r["cosine"]) for r in checks)>.99998
assert max(abs(float(r["original"])-float(r["loss"])) for r in checks)<.001
print("Verified 28 paired training inputs, 7 paired throughput rows and 8 gradient checks.")
refs=set(re.findall(r"@\w+\{([^,]+),", (root.parent/"references.bib").read_text()))
used=set(k for group in re.findall(r"\\cite[tp]?(?:\[[^\]]*\])?\{([^}]+)\}",source) for k in group.split(","))
assert refs==used, (refs-used,used-refs)
print(f"Verified 12 main and 8 one-block decoding rows, 863 PG19 records, PPL, read volume, {len(used)} references.")

from verify65 import verify
verify()

# The primary stream and the layout sweep must use the same weights and prefixes.
from verify65 import check as check_line
intervals = json.loads((root / '70_intervals.json').read_text())['ssd']
runs = json.loads((root / '71_runs.json').read_text())
for key, label in zip(('host','released','exact','fast'), ('SSD buckets','Device buckets',
                      'Joint records, all candidates','Joint records, eight-page shortlist')):
    run = runs['bench'][key]
    assert run['sha']==intervals[0]['sha']
    assert run['digests']==[r['digest'] for r in intervals[1:]]
    check_line([label, f"{run['prefill']:,.0f}", f"{run['decode']:.2f}", f"{run['peak']:,.2f}",
                *(f"{run[k]:.2f}" for k in ('read','write','sec'))])
for k, v in runs['gates'].items():
    last=v['at_limit']
    values=(v['hits']/v['n'], v['unchanged']/5120, last['recall'], last['same4'])
    check_line([k, *(f'{x*100:.2f}' for x in values), f"{v['pages']:,}"])
for k,label in [(16,'64k'),(20,'1M'),(22,'4M'),(24,'16M'),(26,'64M')]:
    counts=[label]
    for group in ('qwen3_all','deepseek_all'):
        r=get('72_types',group=group,length=2**k)
        counts.extend(f'{float(r[key]):,.0f}' for key in ('n','types_mean','live64'))
    check_line(counts)
for row in rows('73_precision'):
    check_line([row['state'],row['kv'], f"{float(row['state_MiB']):.2f}",row['disk_MiB'],
                f"{float(row['PPL']):.2f}",row['same_lm'],row['exact'],row['same_copy']])
assert len(rows('73_precision'))==4 and len(runs['gates'])==5
print('Verified 4 storage layouts, 5 page budgets, 10 token counts and 4 precision variants.')

# Figure 3 and Table 3 use one frozen checkpoint and separate evaluation streams.
for k in (8,128,1024):
    expected=[]
    for task in ("copy","many"):
        r=get("65_tasks",k=k,kind=task,texts=4)
        if task == "copy":
            expected.append(f"{int(r['all_visible']):,}/{int(r['targets']):,}")
        expected.extend([f"{int(r['correct']):,}/{int(r['targets']):,}",f"{r['exact']}/{r['n']}"])
    pairs=get("65_tasks",k=k,kind="update",texts=4)
    check(str(k)+"k" if k<1024 else "1M",expected+[pairs["switched"]+"/128",pairs["exact"]+"/128"])
book=rows("65_paired",panel="continuous",k=1024)
assert len(book)==7
for key in ("65_ablation","65_age"):
    series=rows(key)
    assert len(series)==14
    for r in series:
        ref=next(x for x in book if x["shift"]==r["shift"])
        assert r["target"]==ref["target"] and abs(float(r["before"])-float(ref["joint"]))<1e-5
        assert float(r["after"])>float(r["before"])
print("Verified distance table, 7 matched endings and 28 interventions.")

assert len(rows("74_prefix"))==7
for r in rows("74_prefix"):
    assert float(r["future_grad"])==float(r["first_forbidden"])==0
    assert max(float(r["forward"]),float(r["prefix_grad"]))<.004
    get("74_paired",tokens=r["n"])
print("Verified all seven terminal causal masks and visible-prefix V gradients.")

# Derive the abstract and introduction metrics from the separate evaluation and timing runs.
f=intervals[-1]
index, kv = (4*x/f["n"] for x in f["decode_io"][:2])
assert index<=48 and kv<=32
copy=get("65_tasks",kind="copy",k=1024,texts=4)
intro=(root.parent/"sections/intro.tex").read_text()
abstract=(root.parent/"sections/abstract.tex").read_text()
assert f"{index:.2f}" in intro and f"{kv:.0f}"+r"\,KiB" in intro
# Per block: four lookup pages, two maintenance reads, four KV pages.
max_read_kib = 2 * (4 + 2 + 4) * 4
assert index + kv <= max_read_kib
assert f"at most {max_read_kib}"+r"\,KiB" in abstract
matched = get("52_held", metric="copy_64")
for arm in ("identity", "full12"):
    assert f"{float(matched[arm]):.2f}"+r"\%" in abstract
for arm in ("identity", "full12"):
    for metric in ("copy_64", "many_5"):
        assert f"{float(get('52_held',metric=metric)[arm]):.2f}"+r"\%" in intro
language_test = get("60_paired", panel="test", step=40960)
for arm in ("u4","full12"):
    assert f"{float(language_test[arm]):.2f}" in abstract
remote = (root.parent/"sections/remote.tex").read_text()
for k in (8,128,1024):
    fixed = get("65_tasks", kind="copy", k=k, texts=4)
    assert fixed["n"] == copy["n"] and f"{fixed['exact']}/{fixed['n']}" in remote
timing = json.loads((root/"70_intervals.json").read_text())
ssd, dense = (timing[a][-1] for a in ("ssd", "full"))
assert f"{100*ssd['peak']/dense['peak']:.1f}"+r"\%" in abstract
assert f"{ssd['rate']/dense['rate']:.2f}"+r"\times" in abstract
training = get("74_paired", tokens=1048576)
assert f"{float(training['folio'])/float(training['full']):.2f}"+r"\times" in abstract
assert f"{100*int(copy['all_visible'])/int(copy['targets']):.2f}" in remote
assert f"{100*int(copy['correct'])/int(copy['targets']):.2f}" in remote
for arm in ("ssd","full"):
    run=json.loads((root/"70_intervals.json").read_text())[arm][-1]
    assert f"{run['rate']:.2f}" in intro and f"{run['peak']:,.0f}" in intro
for arm in ("folio","full"):
    assert f"{float(get('74_paired',tokens=1048576)[arm]):,.0f}" in intro
print("Verified opening claims against storage, retrieval and training records.")

# Original 12-layer comparison. Each entry records the number of correct
# consecutive predictions before the first error, capped at the answer length.
controls = json.loads((root / 'copy_controls.json').read_text())
names = dict(W='SWA', D='Gated DeltaNet', L='Ledger', F='Full')
ref = controls['F12']
assert len(ref['train']) == 82 and ref['train']['8000'][0] == 131072000
for code, model in controls.items():
    assert model['train'] == ref['train']
    assert model['pattern'] == code[0]*11 + ('F' if code[-1] != '0' else code[0])
    lengths = {32: [], 256: []}
    for split, sizes in [('measure', (256, 96)), ('precision', (512, 640))]:
        for k, n in zip((32, 256), sizes):
            trial = model[split][str(k)]
            assert trial['digest'] == ref[split][str(k)]['digest']
            assert len(trial['lengths']) == n and all(0 <= x <= k for x in trial['lengths'])
            lengths[k].extend(trial['lengths'])
    fields = [names[model['pattern'][-1]], f"{sum(x>0 for x in lengths[32])}/768",
              f"{lengths[32].count(32)}/768", f"{lengths[256].count(256)}/736"]
    if code.endswith('0'):
        fields += ['---'] * 3
    else:
        access = model['access']
        assert access['base']['lengths'] == lengths[32][:256]
        for mode in ('base','full-first-only','full-after-first'):
            assert len(access[mode]['lengths']) == 256
            fields.append(str(access[mode]['lengths'].count(32)))
        assert [x>0 for x in access['base']['lengths']] == [x>0 for x in access['full-first-only']['lengths']]
    check(names[code[0]], fields)
access = controls['L1']['access']
assert sum(x >= 16 for x in access['base']['lengths']) == access['swap16']['kept16'] == access['sham16']['kept16'] == 230
assert access['swap16']['follow16'] == 228 and access['sham16']['follow16'] == 0
print("Verified seven matched copy controls, four last-layer interventions and step-16 value swaps.")

# Compare per-passage outcomes across the original SSD implementation and
# the two chunked replays. A match of totals alone could hide swapped failures.
passages = rows('65_passages')
assert len(passages) == 128
for k in (8, 16, 32, 64, 128, 256, 512, 1024):
    sample = [r for r in passages if int(r['k']) == k]
    free = get('65_free', k=k)
    actual = get('65_replay', k=k, mode='actual')
    gold = get('65_replay', k=k, mode='gold')
    assert [int(r['sample']) for r in sample] == list(range(1, 17))
    assert {(int(r['cue']),int(r['length'])) for r in sample} == {
        (w,n) for w in (6,10,14,20) for n in (8,16,32,64)}
    for r in sample:
        assert len({r[field] == r['length'] for field in ('greedy','replay','gold','prefix')}) == 1
    def total(field):
        return sum(int(r[field] or 0) for r in sample)
    assert total('length') == 480
    assert sum(int(r['prefix']) > 0 for r in sample) == int(free['first'])
    passed = sum(r['prefix'] == r['length'] for r in sample)
    for field, snapshot in [('greedy',free), ('replay',actual), ('gold',gold)]:
        assert total(field) == int(snapshot['right']) and passed == int(snapshot['exact'])
    for field, key in [('agree','agree'), ('visible','visible'), ('error_agree','agree_at_error'),
                       ('error_visible','seen_at_error')]:
        assert total(field) == int(actual[key])
    assert total('gold_visible') == int(gold['visible'])
    check('1M' if k==1024 else f'{k}k', [free['first']+'/16',free['right'],free['exact'],
          actual['right'],actual['exact'],actual['agree'],gold['right'],gold['exact']])
assert sum(r['greedy'] == r['length'] for r in passages) == 93
for k in (8, 128, 1024):
    copy_row = get('65_tasks', k=k, kind='copy', texts=4)
    original = get('64_retrieval', k=k, kind='copy', arm='long')
    missing, visible = json.loads(original["read_hist"])
    assert visible == int(copy_row["all_visible"]) and missing+visible == int(copy_row["targets"])
    assert all(copy_row[a] == original[b] for a,b in [('exact','exact'),('correct','single'),('targets','total')])
    pair = get('65_tasks',k=k,kind='update',texts=4)
    assert pair['all_visible'] == pair['targets'] == '256'
print('Verified all 128 passage verdicts, 93 passes, replay agreement and matched copy panels.')

# Independent development studies in Appendices A, C, D and E.
for tag, label in [('evidencespanplainD3301',r'Gated DeltaNet $\times 2$'),
                   ('evidencespanplainL3301',r'Ledger $\times 2$'),
                   ('evidencespanL3301','Token recurrence + Ledger')]:
    raw = [get('33_accuracy', tag=tag, split='nightbooks', length=8192, mode='joint', task=t)
           for t in ('copy','far_update')]
    assert raw[1]['page'] == '1.0'
    check(label,[f'{int(n):,}' for n in (raw[0]['exact'],raw[1]['both_top'],raw[1]['exact'])])
for tag, label in [('equal','Separate 8, 6, 4 & Mixed'),('u2','2 & Mixed'),('u3','3 & Mixed'),
                   ('u4','4 & Mixed'),('u8','8 & Mixed'),('s2','2 & Local 2'),('s3','3 & Local 3'),
                   ('s4','4 & Local 4'),('w4','4 & Fixed 8'),('c4','4 & Shared projection')]:
    r=get('43_comparison' if tag in {'w4','c4'} else '42_comparison',tag=tag)
    check(label,[r['fresh_all'],str(int(r['free6'])+int(r['free10'])),f"{int(r['copy64']):,}",
                 r['stream_all'],r['stream_1m'],r['ppl']])
for arm,label in [('u4','One block'),('double','Two blocks'),('full12','Full attention, twelve layers'),
                  ('full6','Full attention, six layers'), ('detached','Two blocks, stopped gradient'),
                  ('identity','Two blocks, continuous residual')]:
    scores = rows('51_scores',panel='test',arm=arm)
    check(label,[f"{float(r['ppl']):.2f}" for r in scores]+['---']*(4-len(scores)))
for r in rows('61_panels',cohort='all'):
    check('1M' if r['k']=='1024' else r['k']+'k',
          [r['n']]+[f'{float(r[x]):.2f}' for x in ('u8','u','f8','f')])
import math
for k in (8,1024):
    center = get('65_paired',panel='continuous',k=k,shift=0)
    assert abs(math.exp(float(center['joint']))-float(get('64_language',k=1024,arm='long')['ppl8' if k==8 else 'ppl']))<1e-5
print('Verified single-block, address, depth and matched language panels, including the central 1M ending.')

# Frozen reader controls and separately trained comparison.
for key,label in [('ref','Both reads'),('no_first','Remove first read'),
                  ('fixed_second','Remove first, replay second lookup'),
                  ('no_second','Remove second read'),('two_each','Two pages per block'),
                  ('late','Train with second read alone')]:
    check(label, [format(float(get('48_ablation',metric=m,reference='late' if key=='ref' else key)
                           ['arm' if key=='ref' else 'ref']),'.2f') for m in ('copy_64','many_5','update_2')])
for arm,label in [('initial','Fixed & Joint-8k'),('reset',' & Reset at 8k'),
                  ('long',' & Folio-Joint')]:
    r=get('64_retrieval',k=1024,kind='copy',arm=arm)
    check(label,[f"{json.loads(r['read_hist'])[1]:,}/4,096",f"{int(r['single']):,}/4,096",r['exact']+'/64'])
for arm,label in [('reset','Variable lengths & Reset at 8k'),('long',' & Folio-Joint')]:
    r=get('64_growth',k=1024,arm=arm)
    check(label,[r['page']+'/448',r['right']+'/448',r['exact']+'/24'])
for trial,base,version,label in [(45,'b44','b45','Shallow fusion'),(46,'b45','window','SWA kernel'),
                               (46,'b45','reader','Reader kernel'),(46,'b45','b46','Both kernels'),
                               (47,'b46','queue','Grouped submission')]:
    trial=json.loads((root/f'{trial}_metrics.json').read_text())['paired']['32768']
    old,new=trial[base]['tps'],trial[version]['tps']
    check(label,[f'{old:.2f}',f'{new:.2f}',f'{(new/old-1)*100:.1f}'+r'\%'])
for r in rows('55_paired',job='both'):
    label={'full':'Resident graph','fg':'Compact offload','fgctmvqhn':'Replay',
           'fgctmvqhpdbn':'Replay and batched offload'}[r['arm'].split('_')[0]]
    check(label,[f"{float(r['peak']):.2f}",f"{float(r['tps']):,.0f}",f"{100*float(r['retention']):.2f}"+r'\%'])
print('Verified reader ablations, matched copy and visibility counts, kernel timings and replay schedules.')
