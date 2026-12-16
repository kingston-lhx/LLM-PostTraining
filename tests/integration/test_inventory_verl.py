import asyncio,json
import torch
import numpy as np
from tensordict import TensorDict
from verl import DataProto
from src.agent.manager import Manager
from src.agent.env import task
from src.agent.tool import Inventory
from verl.tools.schemas import OpenAIFunctionToolSchema
from pathlib import Path
import yaml

def test_verl_episode(tmp_path,monkeypatch):
    monkeypatch.setenv('AGENT_OUT',str(tmp_path))
    schema=yaml.safe_load(Path('configs/inventory.yaml').read_text())['tools'][0]['tool_schema']
    tool=Inventory({},OpenAIFunctionToolSchema.model_validate(schema))
    args=dict(op='lookup',value='P22')
    async def run():
        await tool.create('id',seed=22)
        reply,_,_=await tool.execute('id',args)
        assert await tool.calc_reward('id')==1
        await tool.release('id')
        return reply.text
    obs=asyncio.run(run())
    msgs=[dict(role='assistant',tool_calls=[dict(function=dict(name='inventory',arguments=args))]),
          dict(role='tool',content=obs),dict(role='assistant',content='FINAL: '+str(task(22)['gold']))]
    b=TensorDict(dict(attention_mask=torch.tensor([[1,1,1,1,1,0]]),responses=torch.tensor([[1,2,3,4,0]]),
                      response_mask=torch.tensor([[1,0,0,1,0]])),batch_size=[1])
    data=DataProto(batch=b,non_tensor_batch={k:np.array([v],dtype=object) for k,v in
        dict(messages=dict(messages=msgs),extra_info=dict(seed=22),reward_scores=dict(inventory=1.)).items()})
    result=Manager(None)(data,return_dict=True)
    assert result['reward_tensor'].tolist()==[[0,0,0,1,0]]
    assert json.loads((tmp_path/'episodes.jsonl').read_text())['action_mask']==[1,0,0,1]
