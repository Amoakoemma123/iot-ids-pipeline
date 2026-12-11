"""Part A sampling frame (PROTOCOL.md). Queries OpenAlex once, saves the frame, shuffles with a fixed seed.
No personal data is sent: generic User-Agent, no mailto."""
import json, random, time, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).parent
UA = {'User-Agent': 'research-audit-script'}
DATASETS = ['UNSW-NB15', 'UNSW_NB15', 'TON_IoT', 'ToN-IoT', 'TON-IoT', 'CICIDS2017', 'CIC-IDS2017', 'CIC-IDS-2017']
SELECT = 'id,doi,title,publication_year,type,primary_location,open_access,best_oa_location,is_retracted,authorships'


def get(url):
    for i in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:
            print('retry', i, e); time.sleep(5 * (i + 1))
    raise RuntimeError(url)


FILTER = ('title_and_abstract.search:' + '|'.join(DATASETS) +
          ',publication_year:2023-2026,type:article,is_oa:true,is_retracted:false'
          ',primary_location.source.is_core:true')   # amendment 1 (PROTOCOL.md)
N_SAMPLE, SEED = 400, 20261206


def draw():
    """OpenAlex server-side random sample with a fixed seed (one frame, reproducible)."""
    rows = []
    for page in (1, 2):
        url = 'https://api.openalex.org/works?' + urllib.parse.urlencode(
            {'filter': FILTER, 'sample': N_SAMPLE, 'seed': SEED, 'per_page': 200, 'page': page, 'select': SELECT})
        d = get(url); rows += d['results']; time.sleep(1)
    u = 'https://api.openalex.org/works?' + urllib.parse.urlencode({'filter': FILTER, 'per_page': 1})
    return rows, get(u)['meta']['count']


if __name__ == '__main__':
    rows, count = draw()
    seen, items = set(), []
    for w in rows:                       # keep OpenAlex sample order, drop duplicate DOIs
        k = (w.get('doi') or w['id']).lower()
        if k not in seen:
            seen.add(k); items.append(w)
    meta = {'queried': time.strftime('%Y-%m-%d %H:%M'), 'filter': FILTER, 'population': count,
            'sample': N_SAMPLE, 'seed': SEED, 'n': len(items),
            'note': 'screen in this order until 50 included (PROTOCOL.md)'}
    (OUT / 'frame.json').write_text(json.dumps({'meta': meta, 'items': items}, indent=1), encoding='utf-8')
    print('frame', len(items))
