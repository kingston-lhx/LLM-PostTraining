"""Low frequency local monitoring, never signal training processes."""
import time,subprocess,re,datetime,json
from pathlib import Path
out=Path('outputs/formal')
ray=Path('/tmp/ray/session_latest/logs')
last=None
while True:
    try:
        name='baseline'
        for n in ['dynamic','combined']:
            if (out/n/'train.log').exists(): name=n
        pid='69506'
        if name!='baseline':
            with (out/name/'train.log').open(errors='replace') as f:
                ids=re.findall(r'TaskRunner pid=([0-9]+)',f.read(500000))
                pid=ids[0] if ids else ''
        worker=next(ray.glob(f'worker-*-{pid}.out'),None) if pid else None
        step=0
        if worker:
            raw=worker.read_text(errors='replace')
            metrics=re.findall(r'step:([0-9]+) .*?actor/grad_norm:([^ ]+)',raw)
            if metrics: step=int(metrics[-1][0])
            if step==100 and not (out/(name+'.snapshot')).exists():
                (out/(name+'.snapshot')).write_text(raw)
        stamp=datetime.datetime.now().isoformat(timespec='seconds')
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],timeout=15,text=True).strip()
        mem=Path('/sys/fs/cgroup/memory.current').read_text().strip()
        with (out/'resources.jsonl').open('a') as f:
            print(json.dumps([stamp,name,step,gpu,mem]),file=f)
        if step and last!=(name,step//10):
            with open('PROJECT_STATUS.md','a') as f:
                print(f"{stamp} {name} Worker {pid} step={step} GPU(MiB,%)={gpu} memory={mem} bytes",file=f)
            last=(name,step//10)
    except Exception as e:
        print(repr(e),flush=True)
    if (out/'queue.exit').exists():break
    time.sleep(300)
