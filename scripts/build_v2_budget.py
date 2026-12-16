from pathlib import Path
import difflib,shutil,yaml
root=Path('third_party/dapo_import/recipe/dapo')
dest=Path('outputs/v2/extension/recipe/dapo')
dest.mkdir(parents=True)
for folder in [dest,dest.parent]: (folder/'__init__.py').touch()
shutil.copytree(root/'config',dest/'config')
shutil.copy(root/'main_dapo.py',dest)
src=(root/'dapo_ray_trainer.py').read_text()
text=src
cfg=yaml.safe_load(Path('configs/v2.yaml').read_text())['budget']
assert cfg['target']==4058737 and cfg['schedule']=='constant'
for key,block in [
 ('        for epoch in range(self.config.trainer.total_epochs):',
  '        from src.v2.budget import Budget\n        budget = Budget(%d)\n'%cfg['target']),
 ('                    if not self.config.algorithm.filter_groups.enable:',
  '                    budget.record(new_batch, self.config.trainer.default_local_dir, self.global_steps)\n'),
 ('                    # === Updating ===',
  '                    reached = budget.select(batch, self.config.trainer.default_local_dir, self.global_steps)\n                    is_last_step = reached or is_last_step\n')]:
    assert src.count(key)==1,key
    text=text.replace(key,block+key)
compile(text,'budget','exec')
(dest/'dapo_ray_trainer.py').write_text(text)
(dest/'changes.diff').write_text(''.join(difflib.unified_diff(src.splitlines(True),text.splitlines(True))))
