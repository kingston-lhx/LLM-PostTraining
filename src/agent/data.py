import pandas as pd
from src.agent.env import task

def build(seed):
    t=task(seed)
    return dict(data_source='inventory',prompt=[dict(role='user',content=t['query']+' /no_think')],
        ability='tools',reward_model=dict(style='rule',ground_truth=str(t['gold'])),
        extra_info=dict(index=seed,seed=seed,tools_kwargs=dict(inventory=dict(create_kwargs=dict(seed=seed)))))

if __name__=='__main__':
    for split,start,n in [('train',1000,128),('val',2000,8),('test',3000,64)]:
        pd.DataFrame(map(build,range(start,start+n))).to_parquet(f'data/processed/inventory_{split}.parquet')
