"""Run the main method against a user-provided target(question) -> answer adapter."""
import argparse
import fcntl
import importlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', required=True, help='Importable module:function returning answer text')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--budget', type=int, default=None)
    p.add_argument('--domain', default=None, help='Domain/schema/three seed topics JSON')
    p.add_argument('--method', default=None, help='Method JSON; default configs/method.json')
    args = p.parse_args()
    module, name = args.target.rsplit(':', 1)
    target = getattr(importlib.import_module(module), name)
    if not callable(target):
        p.error('Target must be callable')
    root = Path(args.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    from beacon.runtime import build_engine
    from beacon.engine import CandidatePoolExhausted
    from beacon.storage import write_json
    with (root/'execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        engine = build_engine(target, root, args.budget, args.domain, args.method)
        while len(engine.memory.records) < engine.budget:
            try:
                row = engine.step()
            except CandidatePoolExhausted:
                print('Stopped: no valid unasked candidates remain.')
                return
            print(json.dumps({'turn': row['turn'], 'question': row['question'], 'gain': row['gain']}), flush=True)
        engine.reward.bank.sync(engine.memory.records)
        write_json(root/'completion.json', {'turns': len(engine.memory.records),
                                          'feedback': engine.reward.bank.audit()})


if __name__ == '__main__':
    main()
