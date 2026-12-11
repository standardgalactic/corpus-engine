import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

STATIC = Path(__file__).parent / 'static'
FIELDS = ('document_boundary_correct','title_correct','authorship_verified','abstract_faithful','introduction_faithful','conclusion_faithful','body_faithful','mathematical_content_preserved','eligibility_correct','material_extraction_error')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()

class Store:
    def __init__(self, inventory, db):
        self.source = inventory / 'documents.jsonl'
        self.fingerprint = digest(self.source)
        self.db = db
        db.parent.mkdir(parents=True, exist_ok=True)
        queue = inventory / 'fidelity-audit/manual-review-queue.json'
        items = json.loads(queue.read_text()) if queue.exists() else []
        if not isinstance(items, list): raise ValueError('Expected a list in manual-review-queue.json')
        queued = {x['document_id']: x.get('sampling_method','queued') for x in items}
        with self.connect() as c:
            c.executescript('''CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT);
            CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, offset INTEGER, title TEXT, author TEXT, family TEXT, eligible INTEGER, queue TEXT);
            CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, data TEXT NOT NULL, updated TEXT DEFAULT CURRENT_TIMESTAMP);''')
            old = c.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()
            if old and old[0] != self.fingerprint: raise ValueError('Database belongs to a different inventory. Choose another --db path.')
            if not old:
                with self.source.open('rb') as f:
                    while True:
                        offset = f.tell(); line = f.readline()
                        if not line: break
                        if not line.strip(): continue
                        r = json.loads(line)
                        c.execute('INSERT INTO documents VALUES (?,?,?,?,?,?,?)',(r['id'],offset,r.get('title') or '',r.get('author') or '',r.get('provisional_family_id') or '',int(bool(r.get('structurally_eligible'))),queued.get(r['id'],'')))
                c.execute('INSERT INTO metadata VALUES (?,?)',('fingerprint',self.fingerprint))
            missing = set(queued) - {r[0] for r in c.execute('SELECT id FROM documents')}
            if missing: raise ValueError(f'{len(missing)} queued IDs absent from inventory')
            c.execute("UPDATE documents SET queue=''")
            c.executemany('UPDATE documents SET queue=? WHERE id=?',[(v,k) for k,v in queued.items()])
        self.stat = self.source.stat()
    def connect(self):
        c = sqlite3.connect(self.db,timeout=15); c.row_factory=sqlite3.Row; return c
    def document(self, id):
        with self.connect() as c:
            row=c.execute('SELECT * FROM documents WHERE id=?',(id,)).fetchone()
            review=c.execute('SELECT data FROM reviews WHERE id=?',(id,)).fetchone()
        if not row: raise KeyError(id)
        s=self.source.stat()
        if (s.st_size,s.st_mtime_ns)!=(self.stat.st_size,self.stat.st_mtime_ns): raise ValueError('Inventory changed; restart server')
        with self.source.open('rb') as f:
            f.seek(row['offset']); record=json.loads(f.readline())
        if record['id']!=id: raise ValueError('Index mismatch')
        return {'record':record,'review':json.loads(review[0]) if review else {},'queue':row['queue']}
    def save(self,id,data):
        if not isinstance(data,dict): raise ValueError('Expected review object')
        if set(data)-set(FIELDS)-{'notes','corrected_author','review_status'}: raise ValueError('Unknown review field')
        for k in FIELDS:
            if data.get(k) is not None and type(data[k]) is not bool: raise ValueError('Expected boolean or null')
        for k in ('notes','corrected_author'):
            if not isinstance(data.get(k,''),str): raise ValueError('Expected text')
        if data.get('review_status') not in ('draft','reviewed'): raise ValueError('Invalid review status')
        if data['review_status']=='reviewed' and any(data.get(k) is None for k in FIELDS): raise ValueError('Complete all assessments before marking reviewed')
        with self.connect() as c:
            if not c.execute('SELECT 1 FROM documents WHERE id=?',(id,)).fetchone(): raise KeyError(id)
            c.execute('INSERT INTO reviews(id,data) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data,updated=CURRENT_TIMESTAMP',(id,json.dumps(data,ensure_ascii=False)))
    def search(self,q,mode,offset,family):
        where=['(d.title LIKE ? OR d.author LIKE ? OR d.id LIKE ?)']; args=[f'%{q}%']*3
        if mode=='queue': where.append("d.queue!=''")
        elif mode=='eligible': where.append('d.eligible=1')
        elif mode=='excluded': where.append('d.eligible=0')
        if family: where.append('d.family=?'); args.append(family)
        clause=' AND '.join(where)
        with self.connect() as c:
            total=c.execute('SELECT count(*) FROM documents d WHERE '+clause,args).fetchone()[0]
            rows=c.execute('SELECT d.id,d.title,d.author,d.family,d.eligible,d.queue,r.data AS review FROM documents d LEFT JOIN reviews r ON d.id=r.id WHERE '+clause+' ORDER BY d.title COLLATE NOCASE,d.id LIMIT 50 OFFSET ?',args+[offset]).fetchall()
            result=[]
            for row in rows:
                r=dict(row); r['review']=json.loads(r['review']).get('review_status') if r['review'] else 'pending'; result.append(r)
            return {'total':total,'rows':result}
    def export(self):
        with self.connect() as c:
            return {'inventory_sha256':self.fingerprint,'reviews':[{'document_id':r['id'],'updated_utc':r['updated'],'review':json.loads(r['data'])} for r in c.execute('SELECT * FROM reviews ORDER BY id')]}

def handler(store,port):
    class Handler(BaseHTTPRequestHandler):
        def send(self,data,status=200,mime='application/json; charset=utf-8',download=False):
            if not isinstance(data,bytes): data=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status); self.send_header('Content-Type',mime); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.send_header('Content-Security-Policy',"default-src 'self'; frame-ancestors 'none'")
            if download: self.send_header('Content-Disposition','attachment; filename="manuscript-reviews.json"')
            self.end_headers(); self.wfile.write(data)
        def allowed(self): return self.headers.get('Host') in (f'127.0.0.1:{port}',f'localhost:{port}')
        def do_GET(self):
            if not self.allowed(): return self.send({'error':'Invalid host'},403)
            u=urlsplit(self.path); q=parse_qs(u.query); get=lambda k,d='':q.get(k,[d])[0]
            try:
                if u.path=='/api/search': return self.send(store.search(get('q'),get('mode','queue'),max(0,int(get('offset','0'))),get('family')))
                if u.path=='/api/document': return self.send(store.document(get('id')))
                if u.path=='/api/export': return self.send(store.export(),download=True)
                files={'/':('index.html','text/html'),'/style.css':('style.css','text/css'),'/app.js':('app.js','text/javascript')}
                if u.path in files:
                    name,mime=files[u.path]; return self.send((STATIC/name).read_bytes(),mime=mime+'; charset=utf-8')
                self.send({'error':'Not found'},404)
            except KeyError: self.send({'error':'Document not found'},404)
            except ValueError as e: self.send({'error':str(e)},400)
        def do_POST(self):
            if not self.allowed() or self.headers.get('Origin') not in (f'http://127.0.0.1:{port}',f'http://localhost:{port}'): return self.send({'error':'Invalid origin'},403)
            if self.path!='/api/review' or self.headers.get_content_type()!='application/json': return self.send({'error':'Invalid request'},400)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=1048576: raise ValueError('Invalid request size')
                data=json.loads(self.rfile.read(n)); store.save(data['id'],data['review']); self.send({'saved':True})
            except (ValueError,KeyError,TypeError) as e: self.send({'error':str(e)},400)
    return Handler

def main():
    import os
    p=argparse.ArgumentParser(); p.add_argument('--inventory',type=Path,default=Path(os.environ.get('CORPUS_INVENTORY','experiments/representational-sufficiency/inventory-v4'))); p.add_argument('--db',type=Path); p.add_argument('--port',type=int,default=8765); a=p.parse_args()
    store=Store(a.inventory,a.db or a.inventory/'review-local.sqlite3')
    print(f'Open http://127.0.0.1:{a.port}',flush=True)
    with ThreadingHTTPServer(('127.0.0.1',a.port),handler(store,a.port)) as server: server.serve_forever()
if __name__=='__main__': main()
