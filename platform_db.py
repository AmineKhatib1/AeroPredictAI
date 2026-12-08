"""Persistance SQLite locale. Un jeu de données et ses résultats sont versionnés par empreinte."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).resolve().parent / 'data' / 'platform.db'
SECTORS = ('aero', 'rail', 'industry', 'energy')

@contextmanager
def connect(path=DB_PATH, readonly=False):
    path = Path(path).resolve()
    if readonly:
        conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys=ON')
    try:
        with conn:
            yield conn
    finally:
        conn.close()

def init_db(path=DB_PATH):
    with connect(path) as c:
        c.executescript('''
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY, sector TEXT NOT NULL, name TEXT NOT NULL,
            kind TEXT NOT NULL, fingerprint TEXT NOT NULL, row_count INTEGER NOT NULL,
            columns_json TEXT NOT NULL, csv_data TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(sector, name, kind, fingerprint));
        CREATE TABLE IF NOT EXISTS analyses (
            dataset_id INTEGER PRIMARY KEY REFERENCES datasets(id),
            profile_json TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS predictions (
            dataset_id INTEGER NOT NULL REFERENCES datasets(id),
            engine_id INTEGER NOT NULL, cycle INTEGER NOT NULL,
            rul_predicted REAL NOT NULL, rul_reference REAL, anomaly_score REAL,
            PRIMARY KEY(dataset_id, engine_id, cycle));
        ''')

def _dataset(c, sector, name, kind, frame):
    if sector not in SECTORS:
        raise ValueError('Secteur inconnu')
    csv = frame.to_csv(index=False)
    digest = hashlib.sha256(csv.encode('utf-8')).hexdigest()
    c.execute('INSERT OR IGNORE INTO datasets(sector,name,kind,fingerprint,row_count,columns_json,csv_data) VALUES(?,?,?,?,?,?,?)',
              (sector,str(name)[:200],kind,digest,len(frame),json.dumps(list(frame.columns)),csv))
    return c.execute('SELECT id FROM datasets WHERE sector=? AND name=? AND kind=? AND fingerprint=?',
                     (sector,str(name)[:200],kind,digest)).fetchone()[0]

def save_analysis(sector, name, frame, profile, path=DB_PATH):
    init_db(path)
    with connect(path) as c:
        did = _dataset(c,sector,name,'exploration',frame)
        c.execute('INSERT INTO analyses(dataset_id,profile_json) VALUES(?,?) ON CONFLICT(dataset_id) DO UPDATE SET profile_json=excluded.profile_json,updated_at=CURRENT_TIMESTAMP',
                  (did,json.dumps(profile,ensure_ascii=False,allow_nan=False)))
    return did

def save_predictions(name, frame, kind='benchmark', path=DB_PATH):
    if kind not in ('benchmark','inference'):
        raise ValueError('Type inconnu')
    init_db(path)
    # Les données et prédictions sont sauvegardées dans la même transaction.
    with connect(path) as c:
        did = _dataset(c,'aero',name,kind,frame)
        def number(x):
            return None if pd.isna(x) else float(x)
        rows = [(did,int(r.engine_id),int(r.cycle),float(r.RUL_predicted),
                 number(getattr(r,'RUL',None)),number(getattr(r,'anomaly_score',None)))
                for r in frame.itertuples(index=False)]
        c.executemany('INSERT OR REPLACE INTO predictions VALUES(?,?,?,?,?,?)',rows)
    return did

def list_datasets(sector=None, path=DB_PATH):
    init_db(path)
    sql = 'SELECT id, sector, name, kind, row_count, created_at FROM datasets'
    args = ()
    if sector:
        sql += ' WHERE sector=?'; args=(sector,)
    with connect(path,readonly=True) as c:
        return [dict(r) for r in c.execute(sql+' ORDER BY id DESC LIMIT 100',args)]

def dataset_profile(dataset_id, sector=None, path=DB_PATH):
    init_db(path)
    sql = 'SELECT d.id,d.sector,d.name,d.kind,a.profile_json FROM datasets d JOIN analyses a ON a.dataset_id=d.id WHERE d.id=?'
    args=[int(dataset_id)]
    if sector:
        sql+=' AND d.sector=?'; args.append(sector)
    with connect(path,readonly=True) as c:
        row=c.execute(sql,args).fetchone()
    if row is None:
        return {'error':'Analyse introuvable dans ce périmètre.'}
    result=dict(row); result['profile']=json.loads(result.pop('profile_json'))
    return result

def priority_engines(limit=5, dataset_id=None, sector=None, path=DB_PATH):
    if sector not in (None,'aero'):
        return {'error':'Aucun modèle RUL aéronautique dans ce secteur.'}
    init_db(path)
    limit=max(1,min(20,int(limit)))
    with connect(path,readonly=True) as c:
        if dataset_id is None:
            row=c.execute("SELECT MAX(id) FROM datasets WHERE sector='aero' AND kind='benchmark'").fetchone()
            dataset_id=row[0]
        if dataset_id is None:
            return {'error':'Enregistrer le benchmark dans la vue flotte.'}
        meta=c.execute("SELECT id,name,kind,created_at FROM datasets WHERE id=? AND sector='aero' AND kind IN ('benchmark','inference')",(int(dataset_id),)).fetchone()
        if meta is None:
            return {'error':'Jeu de prédictions introuvable.'}
        rows=c.execute('''SELECT p.engine_id,p.cycle,p.rul_predicted,p.rul_reference,p.anomaly_score
          FROM predictions p JOIN (SELECT engine_id,MAX(cycle) AS last_cycle FROM predictions
          WHERE dataset_id=? GROUP BY engine_id) m ON p.engine_id=m.engine_id AND p.cycle=m.last_cycle
          WHERE p.dataset_id=? ORDER BY p.rul_predicted ASC LIMIT ?''',(int(dataset_id),int(dataset_id),limit))
        return {'dataset':dict(meta),'unit':'cycles','mode':'historical snapshot, not live', 'engines':[dict(r) for r in rows]}
