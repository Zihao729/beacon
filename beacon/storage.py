"""Per-stage atomic files, small commits, and periodic state snapshots."""
from pathlib import Path
import json
import os
import pickle
import tempfile


def atomic_bytes(path, data):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp = tempfile.mkstemp(prefix='.'+path.name+'.',dir=str(path.parent))
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path, value):
    atomic_bytes(path,(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode())


def read_json(path):
    return json.loads(Path(path).read_text())


class Journal:
    def __init__(self, root):
        self.root = Path(root);self.root.mkdir(parents=True,exist_ok=True)

    def stage(self, turn, name):
        return self.root/'turns'/f'{turn:04d}'/(name+'.json')

    def cached(self, turn, name, operation):
        path = self.stage(turn,name)
        if path.exists():
            return read_json(path)
        value = operation();write_json(path,value);return value

    def commits(self):
        paths = sorted((self.root/'turns').glob('*/commit.json'))
        rows = [read_json(p) for p in paths]
        if [r['turn'] for r in rows] != list(range(1,len(rows)+1)):
            raise ValueError('Missing or repeated committed turn')
        return rows

    def snapshot(self, turn, state):
        path = self.root/'snapshots'/f'{turn:04d}.pkl'
        atomic_bytes(path,pickle.dumps({'turn':turn,'state':state},protocol=4))
        # Keep two recovery points; journals remain the authoritative history.
        for old in sorted(path.parent.glob('*.pkl'))[:-2]:
            old.unlink()

    def restore_snapshot(self, committed):
        paths = [p for p in (self.root/'snapshots').glob('*.pkl') if int(p.stem)<=committed]
        if not paths:
            return 0,None
        with max(paths).open('rb') as f:
            row = pickle.load(f)
        return row['turn'],row['state']
