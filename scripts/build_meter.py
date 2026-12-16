"""Rebuild instrumented recipe from unchanged local verl 0.6."""
from pathlib import Path
import shutil
src = Path('third_party/dapo_import/recipe/dapo')
dest = Path('outputs/meter/recipe/dapo')
dest.mkdir(parents=True)
shutil.copytree(src/'config',dest/'config')
shutil.copy(src/'main_dapo.py',dest)
code=(src/'dapo_ray_trainer.py').read_text()
for key, hook in [
    ('if not self.config.algorithm.filter_groups.enable:', 'from src.rl.sample_cost import record\nrecord(new_batch, cost_root, self.global_steps)'),
    ('# === Updating ===', "record(None, cost_root, self.global_steps, batch.non_tensor_batch['uid'])")]:
    assert code.count(key)==1
    code=code.replace(key,hook.replace('cost_root',"self.config.trainer.default_local_dir.replace('/checkpoints/reasoning_grpo/formal_', '/outputs/formal/')").replace('\n','\n                    ')+'\n                    '+key)
compile(code,'meter','exec')
(dest/'dapo_ray_trainer.py').write_text(code)
for d in [dest,dest.parent]:
    (d/'__init__.py').touch()
