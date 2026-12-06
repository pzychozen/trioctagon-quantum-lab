"""Read-only evidence traversal; bounded to one committed chunk."""
from . import bootstrap
from observatory.storage import load_pack,digest
from pathlib import Path
import sqlite3,json
class Evidence:
    def __init__(self,path):
        self.path=Path(path).resolve();self.plan=json.loads((self.path/'PLAN.json').read_text())
        c=json.loads((self.path/'CURRENT.json').read_text());p=self.path/c['slot']
        if digest(p)!=c['sha256']:raise ValueError('Checkpoint hash mismatch')
        d=load_pack(p,max_bytes=512*1024**2)
        if (d['generation'],d['journal_tip'])!=(c['generation'],c['journal_tip']):raise ValueError('Commit mismatch')
        self.state=d['state'];self.tip=d['journal_tip'];self.db=sqlite3.connect((self.path/'journal.sqlite').as_uri()+'?mode=ro',uri=True)
    def frames(self):
        sql='WITH RECURSIVE chain AS (SELECT * FROM chunks WHERE id=? UNION ALL SELECT c.* FROM chunks c JOIN chain p ON c.id=p.parent) SELECT path,sha256 FROM chain ORDER BY id'
        for name,h in self.db.execute(sql,(self.tip,)):
            p=self.path/name
            if digest(p)!=h:raise ValueError('Chunk hash mismatch: '+name)
            yield from load_pack(p,max_bytes=512*1024**2)['frames']
    def resources(self):
        for (payload,) in self.db.execute('SELECT payload FROM resources ORDER BY id'):yield json.loads(payload)
    def close(self):self.db.close()
