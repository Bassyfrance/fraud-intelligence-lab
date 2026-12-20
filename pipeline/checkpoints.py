"""Resumable hash-verified checkpoint engine derived from original stage code."""
from pathlib import Path
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from .config import sha256, load, dump, require

class Checkpoints:
    def __init__(self, root, context, files, dependencies):
        self.root = Path(root)
        self.context = context
        self.files = files
        self.dependencies = dependencies

    def verified(self, name, cache=None):
        if cache is None:
            cache = {}
        if name in cache:
            return cache[name]
        path = self.root / name
        try:
            m = load(path / '_COMPLETE.json')
            ok = (m['stage'] == name and m['context'] == self.context
                  and set(m['files']) == self.files[name]
                  and set(m['dependencies']) == set(self.dependencies[name])
                  and {p.name for p in path.iterdir()} == self.files[name] | {'_COMPLETE.json'}
                  and all(self.verified(dep, cache) and sha256(self.root / dep / '_COMPLETE.json') == h for dep,h in m['dependencies'].items())
                  and all((path/f).is_file() and not (path/f).is_symlink() and sha256(path/f)==h for f,h in m['files'].items()))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            ok = False
        cache[name] = bool(ok)
        return bool(ok)

    def run(self, name, fn):
        require(name in self.files, 'Unknown checkpoint')
        require(all(self.verified(dep) for dep in self.dependencies[name]), f'{name}: prerequisites not verified')
        if self.verified(name):
            print(f'SKIP {name}: verified', flush=True)
            return
        self.root.mkdir(parents=True, exist_ok=True)
        final = self.root / name
        if final.exists():
            final.rename(self.root / (name + '.incomplete.' + uuid.uuid4().hex))
        work = Path(tempfile.mkdtemp(prefix='.'+name+'.partial.', dir=self.root))
        print(f'RUN {name}', flush=True)
        try:
            fn(work)
            require({p.name for p in work.iterdir()} == self.files[name], 'Unexpected checkpoint output inventory')
            require(all(p.is_file() and not p.is_symlink() for p in work.iterdir()), 'Nonregular checkpoint output')
            files = {p.name: sha256(p) for p in work.iterdir()}
            deps = {dep: sha256(self.root / dep / '_COMPLETE.json') for dep in self.dependencies[name]}
            dump(work / '_COMPLETE.json', {'stage': name, 'context': self.context, 'files': files, 'dependencies': deps, 'completed_utc': datetime.now(timezone.utc).isoformat()})
            os.replace(work, final)
            require(self.verified(name), 'Checkpoint verification failed')
        finally:
            if work.exists():
                shutil.rmtree(work)
        print(f'SAVED {name}', flush=True)

    def status(self):
        cache = {}
        for name in self.files:
            print(('DONE ' if self.verified(name, cache) else 'TODO ') + name)
