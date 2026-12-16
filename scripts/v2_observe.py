"""Read-only stage observer, only writes its own telemetry and status."""
from pathlib import Path
from datetime import datetime
import time,json,subprocess

root=Path('outputs/v2')
last={}
def lines(p):
    if not p.exists(): return []
    return [json.loads(l) for l in p.read_text().splitlines(True) if l.endswith('\n')]
def note(msg):
    with open('PROJECT_STATUS_V2.md','a') as f: print('\n'+datetime.now().isoformat(timespec='seconds')+' '+msg,file=f)
while True:
    try:
        for arm in ('A3_smoke','A4_smoke','A3','A4'):
            p=root/arm/'validated.json'
            if p.exists() and arm not in last:
                d=json.loads(p.read_text())
                note(f"{arm} 验证通过，{d['steps']} 步，{d['tokens']} 个响应 token，最大参数变化 {d['delta']:.6g}。")
                last[arm]=True
        for arm in ['E4','E5']:
            b=lines(root/arm/'budget.jsonl')
            if b and (b[-1]['stop'] or len(b)//10) and last.get(arm)!=(len(b)//10,b[-1]['stop']):
                note(f"{arm} 已采样至第 {len(b)} 个更新边界，累计 {b[-1]['total']} 响应 token。验收以退出码与 verified.csv 为准。")
                last[arm]=(len(b)//10,b[-1]['stop'])
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15).strip()
        with (root/'authorized/resources.jsonl').open('a') as f:
            print(json.dumps([datetime.now().isoformat(),gpu,int(Path('/sys/fs/cgroup/memory.current').read_text())]),file=f)
    except Exception as e: print(repr(e),flush=True)
    if (root/'authorized/exit').exists(): break
    time.sleep(180)
