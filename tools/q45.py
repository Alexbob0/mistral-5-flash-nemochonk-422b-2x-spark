"""Offline cross-checks for the Q45 results and Q46 CPU experiment."""
import csv
import json
from pathlib import Path
import sys
from statistics import median
from q26_elf import fingerprint

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/q45'
LAB = ROOT / 'experiments/q46'


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify():
    sessions = read(DATA / 'sessions.csv')
    assert len(sessions) == 30
    for v, phase, hits in [('Q44','first',6), ('Q45','cold',0), ('Q45','first',10)]:
        rows = [r for r in sessions if r['version']==v and r['phase']==phase]
        assert len(rows)==10 and {int(r['project']) for r in rows}==set(range(10))
        assert all(r['prompt']=='24036' and r['code_found']=='1' for r in rows)
        assert all(r['cached'] in ('0','24036') for r in rows)
        assert sum(int(r['cached']) for r in rows)==24036*hits
    assert (min(float(r['first_s']) for r in rows),max(float(r['first_s']) for r in rows)) == (.2432,.3795)
    gpu = json.loads((DATA / 'gpu.json').read_text())
    assert gpu['restores_by_rank']==[10,10]
    assert [r['cached'] for r in gpu['peer_miss'] if r['code_found']]==[0,25056]
    for key,rate in [('cold_25000',2270),('cold_100000',2616)]:
        r = gpu[key]
        assert abs(r['prompt']/r['sec']-r['tps']) < .001 and round(r['tps'])==rate
    assert gpu['edit']['prompt']-gpu['edit']['cached']==104
    assert len(gpu['batches'])==4
    for name,b in gpu['batches'].items():
        assert len(b['rows'])==4 and all(r['output']==192 for r in b['rows'])
        assert abs(768/b['wall']-b['throughput']) < .01
        if name.startswith('Q45'):
            assert all(r['cached']==0 for r in b['rows'])
    warm = read(DATA / 'warm.csv')
    assert len(warm) == 18
    for task, expected, cached in (('code',92.70,105), ('json',118.47,116)):
        for clients in (1,2,4):
            group = [r for r in warm if r['task']==task and int(r['clients'])==clients]
            assert {r['repeat'] for r in group} == {'1','2','3'}
            for row in group:
                assert int(row['output']) == clients*192
                assert abs(clients*192/float(row['wall_s'])-float(row['tok_s'])) < .01
            if clients==4:
                assert all(int(r['cached'])==cached and int(r['prompt'])==2*cached for r in group)
                assert median(float(r['tok_s']) for r in group)==expected
    kl = json.loads((DATA / 'kl24.json').read_text())
    assert kl['overall']==kl['q44']
    assert kl['short']['n']+kl['long']['n']==kl['overall']['n']==6536
    assert kl['long']['n']==93 and kl['long_conversations']==2 and kl['max_sequence']==2296
    assert round(kl['overall']['kl'],6)==.017319
    assert round(100*kl['overall']['top1'],2)==96.04
    print('Q45 restart, GPU and KL aggregates verified')


def lab():
    repos = read(LAB / 'repos.csv')
    assert len(repos)==len({r['repo'] for r in repos})==99
    assert sum(int(r['card']) for r in repos)==96
    masks = read(LAB / 'masks.csv')
    core = [r for r in masks if r['layer']!='MTP']
    assert len(core)==36 and sum(int(r['dead']) for r in core)==22145703
    assert all(int(r['empty32'])==0 for r in core)
    sparse = [r for r in core if r['layer'] in ('5','12','16')]
    assert sum(int(r['tt_min_cut']) for r in sparse)==176006
    assert sum(int(r['tt_n_short']) for r in sparse)==396
    for align, suffix in [(128,''),(32,'32')]:
        scales = read(LAB / f'scale-sizes{suffix}.csv')
        assert len(scales)==len({(r['layer'],r['expert']) for r in scales})==2116
        sizes = [sum(int(r[k]) for r in scales) for k in ('raw','fixed','adaptive')]
        if align==128:
            assert sizes==[1169719296,406710816,294863456]
        else:
            assert sizes[-1]==294609920
        outputs = read(LAB / ('l12-32.csv' if suffix else 'l12.csv'))
        assert len(outputs)==512 and {int(r['expert']) for r in outputs}==set(range(512))
        assert all(r['layer']=='12' and r['equal_f32']=='1536' for r in outputs)
        live = {r['expert']:int(r['live']) for r in outputs}
        assert sum(7168-n for n in live.values())==int(next(r for r in core if r['layer']=='12')['dead'])
        assert sum(max(0,n-1920) for n in live.values())==50629
        totals = [0,0]
        for r in scales:
            w = ((int(r['live'])+align-1)//align)*align
            assert int(r['raw'])==48*w+344064
            if r['layer']=='12':
                assert int(r['live'])==live[r['expert']]
                totals[int(r['expert'])//256]+=1536*w+896+int(r['adaptive'])-1632*1920
        print('Q46 alignment',align,'scale bytes',sizes,'L12 MiB delta',[round(t/2**20,2) for t in totals])
        if align==32:
            assert [round(t/2**20,2) for t in totals]==[-19.03,-36.53]


if __name__=='__main__':
    if not __debug__:
        sys.exit('Run without -O')
    verify()
    lab()
    if len(sys.argv)>1:
        folder=Path(sys.argv[1])
        for file, count, checksum in (
            ('AllOpt.cubin',222,'6d57eb766d0b2f0f4607e3995c9662e84a24f8a8f0479909cce84e6ab78560f9'),
            ('mistral5-server-tp2.dual',4,'8408e40c91ed32f5714d22a22e99a2747466ea9209a697a7e2acfb92a0745aea')):
            assert fingerprint(folder/file)==(count,checksum),file
            print(file,count,'executable sections match')
