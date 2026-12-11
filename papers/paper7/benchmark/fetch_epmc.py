"""Fallback full text via Europe PMC (open-access XML) for frame items whose direct download failed or was a
bot-challenge page. Untrusted data, never executed. Generic User-Agent; no personal data sent."""
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

OUT = Path(__file__).parent
FT = OUT / 'fulltext'
UA = {'User-Agent': 'research-audit-script'}
API = 'https://www.ebi.ac.uk/europepmc/webservices/rest/'


def get(url, raw=False):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        b = r.read()
    return b if raw else json.loads(b)


def xml_text(x):
    x = x.decode('utf-8', 'ignore')
    x = re.sub(r'(?s)<ref-list.*?</ref-list>', '\n[REFERENCES OMITTED]\n', x)
    x = re.sub(r'</(p|title|sec|tr|caption|label)>', '\n', x)
    x = re.sub(r'</t[dh]>', ' | ', x)
    x = re.sub(r'(?s)<[^>]+>', ' ', x)
    x = re.sub(r'[ \t]+', ' ', x)
    return re.sub(r'\n\s*\n+', '\n', x)


def main(n):
    items = json.load(open(OUT / 'frame.json', encoding='utf-8'))['items'][:n]
    log = []
    for i, w in enumerate(items):
        dst = FT / f'{i:03d}.txt'
        if dst.exists() and dst.stat().st_size > 20000:
            continue
        doi = (w.get('doi') or '').replace('https://doi.org/', '')
        rec = {'i': i, 'doi': doi, 'status': 'none'}
        if doi:
            try:
                q = API + 'search?' + urllib.parse.urlencode({'query': f'DOI:"{doi}"', 'format': 'json', 'resultType': 'lite'})
                hits = get(q)['resultList']['result']
                pmcid = next((h.get('pmcid') for h in hits if h.get('pmcid')), None)
                if pmcid:
                    txt = xml_text(get(API + f'{pmcid}/fullTextXML', raw=True))
                    if len(txt) > 20000:
                        dst.write_text(txt, encoding='utf-8')
                        rec.update(status='ok', pmcid=pmcid, chars=len(txt))
                    else:
                        rec.update(status='short', pmcid=pmcid, chars=len(txt))
            except Exception as e:
                rec['status'] = 'err:' + str(e)[:60]
            time.sleep(0.5)
        log.append(rec); print(rec)
    (OUT / 'fetch_epmc_log.json').write_text(json.dumps(log, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
