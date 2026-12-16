"""Audit indexed paths and staged blobs without echoing matching content."""
import re,subprocess
from pathlib import PurePosixPath
def git(*args): return subprocess.check_output(['git',*args])
blocked={'data','outputs','checkpoints','models','third_party','logs','wandb','runs','.aws','.ssh','.env'}
patterns=[rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----',rb'(?:sk-[a-zA-Z0-9_-]{25,}|hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[a-zA-Z0-9_]{40,}|AKIA[0-9A-Z]{16})',
          rb'https?://[^/\s:@]+:[^/\s@]+@',rb'(?i)(?:password|api_key|secret_access_key|access_token)\s*[:=]\s*["\x27][^"\x27\s]{8,}["\x27]']
paths=[x.decode() for x in git('ls-files','-z').split(b'\0') if x]
assert 'src/data/collator.py' in paths
for test in ['models/a','checkpoints/x','outputs/xx','data/examples','third_party/verl-v0.6.0/LICENSE','.env','a.pem','foo.safetensors']:
    assert not subprocess.run(['git','check-ignore','-q',test]).returncode,test
for name in paths:
    path=PurePosixPath(name)
    assert path.parts[0] not in blocked and path.suffix in ('.md','.txt','.py','.sh','.yaml','.png','.csv','.json',''),name
    assert git('ls-files','-s','--',name).startswith(b'100'),name
    size=int(git('cat-file','-s',':'+name))
    assert size<2*1024**2,name
    if path.suffix!='.png':
        raw=git('show',':'+name)
        assert b'\0' not in raw and not any(re.search(p,raw) for p in patterns),name
print('index audit PASS',len(paths),'files')
