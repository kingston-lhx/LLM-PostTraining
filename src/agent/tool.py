from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse
from src.agent.env import Env

class Inventory(BaseTool):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.sessions={}

    async def create(self,instance_id=None,**kwargs):
        seed=kwargs.get('seed',kwargs.get('create_kwargs',{}).get('seed'))
        self.sessions[instance_id]=Env(int(seed))
        return instance_id,ToolResponse()

    async def execute(self,instance_id,parameters,**kwargs):
        env=self.sessions[instance_id]
        obs=env.step(parameters) if not env.done else 'terminated'
        return ToolResponse(text=obs),0.,{}

    async def calc_reward(self,instance_id,**kwargs):
        return float(self.sessions[instance_id].found)

    async def release(self,instance_id,**kwargs):
        self.sessions.pop(instance_id,None)
