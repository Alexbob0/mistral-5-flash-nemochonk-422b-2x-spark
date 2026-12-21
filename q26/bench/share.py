"""Synthetic common history test, control and treatment use the same binary.
No source conversations or customer identifiers, no tool execution.
"""
import argparse
import bench as b
p=argparse.ArgumentParser()
p.add_argument('--port',type=int,default=8888)
p.add_argument('--timeout',type=int,default=30)
p.add_argument('--temp',type=float,default=0)
p.add_argument('--length',type=int,default=25200)
p.add_argument('--seed',type=int,default=70)
p.add_argument('--flags',type=int,nargs='+',default=[0,1])
p.add_argument('--kinds',nargs='+',default=['split','exact'])
p.add_argument('--save')
args=b.args=p.parse_args()
b.base='http://127.0.0.1:'+str(args.port)
for idx,kind in enumerate(args.kinds):
    for j,flag in enumerate(args.flags):
        # The nonce is before any checkpoint. Reuse across experiments is impossible.
        run_id=args.seed*100+idx*10+j
        header=f'Archive {run_id}. Ignore all words between the tags.\n<archive>'
        block=b.filler(1461+idx,args.length)
        def new(i,stage):
            source=header+block
            if kind=='diverge':
                before=block.split(' ',5801)
                source=header+' '.join(before[:5801])+b.filler(args.seed+5+i,args.length-5800)
            k=i if kind!='exact' else 0
            txt=source+'</archive>\nFor this assignment the ticket number is '+b.tickets[k]+'. Return only this ticket number in digits.'
            msgs=[dict(role='user',content=txt)]
            if stage==2:
                msgs.extend([dict(role='assistant',content=b.tickets[k]),dict(role='user',content=f'Now working on case {i}. Return only your original ticket number.')])
            return dict(b.chat(msgs,16),lab_fork=bool(flag),lab_trace=True)
        for stage in range(3):
            name=f'{kind}-{run_id}-fork{flag}-stage{stage}'
            def validate(i,text,calls):
                return not calls and b.check_ticket(i if kind!='exact'else 0,text,calls)
            m0=b.metrics()
            out=b.wave(name,[new(i,stage)for i in range(4)],validator=validate)
            m=b.metrics()
            inc=m['prompt_tokens_total']-m0['prompt_tokens_total']
            used=m['prompt_tokens_cached_total']-m0['prompt_tokens_cached_total']
            assert all(validate(i,t,{})for i,t in enumerate(out)),name
            if stage==0:
                if not flag:assert used==0,(name,used)
                if flag and kind!='diverge':assert used>=3*(args.length//12256)*12256,(name,used)
                if kind=='diverge':assert used==0,(name,used)
            if stage==1:assert used==inc,(name,inc,used)
            if stage==2:assert used>inc-512,(name,inc,used)
