import pytest
from src.v2.budget import Budget

def test_extra_rollouts_and_boundary():
    b=Budget(100)
    b.add(1,[8]*8)
    assert not b.boundary(1)
    b.add(2,[6]*8)
    b.add(2,[1]*8)
    assert b.boundary(2) and b.total==120
    with pytest.raises(ValueError): b.add(3,[1]*8)

def test_exact_and_duplicate():
    b=Budget(8)
    with pytest.raises(ValueError): b.add(1,[0]*8)
    b.add(1,[1]*8)
    assert b.boundary(1)
    with pytest.raises(ValueError): b.boundary(1)

def test_replay_v1_crossings():
    import json
    for mode,expected in [('dynamic',35),('combined',31)]:
        b=Budget(4058737)
        for e in map(json.loads,open('outputs/formal/'+mode+'/sampling.jsonl')):
            if 'selected' not in e: b.add(e['step'],e['length'])
            elif b.boundary(e['step']): break
        assert b.closed==expected and b.total>=b.target
