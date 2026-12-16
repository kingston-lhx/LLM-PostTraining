"""Measure every generation before filtering, including active overflow."""
import json
import time
from pathlib import Path
import numpy as np


def record(batch, root, step, selected=None):
    if selected is None:
        data = batch.non_tensor_batch
        lengths = batch.batch['attention_mask'][:, -batch.batch['responses'].shape[1]:].sum(-1)
        item = dict(uid=list(map(str, data['uid'])), length=lengths.tolist(),
                    acc=np.asarray(data['acc'], float).tolist(),
                    reward=batch.batch['token_level_rewards'].sum(-1).tolist())
    else:
        item = dict(selected=list(map(str, selected)))
    with (Path(root) / 'sampling.jsonl').open('a') as f:
        print(json.dumps(dict(time=time.time(), step=step, **item)), file=f)
