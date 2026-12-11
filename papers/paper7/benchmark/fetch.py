"""Download open-access full texts for the first N frame items into fulltext/ (untrusted data, never executed)
and extract plain text. Generic User-Agent; no personal data sent."""
import io, json, re, sys, time, urllib.request
from pathlib import Path

OUT = Path(__file__).parent
FT = OUT / 'fulltext'; FT.mkdir(exist_ok=True)
UA = {'User-Agent': 'Mozilla/5.0 (research-audit-script)', 'Accept': 'application/pdf,text/html;q=0.9,*/*;q=0.5'}


def urls(w):
    seen = []
    for loc in [w.get('best_oa_location') or {}, w.get('primary_location') or {}]:
        for k in ('pdf_url', 'landing_page_url'):
            u = loc.get(k)
            if u and u not in seen:
                seen.append(u)
    if w.get('doi'):
        seen.append(w['doi'])
    return seen


def to_text(data, ctype):
    if data[:4] == b'%PDF' or 'pdf' in ctype:
        import fitz   # PyMuPDF
        with fitz.open(stream=data, filetype='pdf') as doc:
            return '\n'.join(p.get_text() for p in doc), 'pdf'
    html = data.decode('utf-8', 'ignore')
    html = re.sub(r'(?is)<(script|style|nav|header|footer)[^>]*>.*?</\1>', ' ', html)
    txt = re.sub(r'(?s)<[^>]+>', ' ', html)
    txt = re.sub(r'&nbsp;', ' ', txt); txt = re.sub(r'[ \t]+', ' ', txt); txt = re.sub(r'\n\s*\n+', '\n', txt)
    return txt, 'html'


def main(n):
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    frame = json.load(open(OUT / 'frame.json', encoding='utf-8'))['items'][:n]
    log = []
    for i, w in enumerate(frame):
        if i < start:
            continue
        dst = FT / f'{i:03d}.txt'
        if dst.exists() and dst.stat().st_size > 20000:
            log.append({'i': i, 'status': 'cached', 'chars': dst.stat().st_size}); continue
        best = None
        for u in urls(w):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r:
                    data = r.read(30_000_000); ctype = r.headers.get('Content-Type', '')
                txt, kind = to_text(data, ctype)
                if best is None or len(txt) > len(best[0]):
                    best = (txt, kind, u)
                if kind == 'pdf' and len(txt) > 20000:
                    break
            except Exception as e:
                print(i, 'fail', u[:80], str(e)[:80])
            time.sleep(1)
        if best:
            dst.write_text(best[0], encoding='utf-8')
            log.append({'i': i, 'status': 'ok', 'kind': best[1], 'url': best[2], 'chars': len(best[0])})
        else:
            log.append({'i': i, 'status': 'none'})
        print(i, log[-1].get('status'), log[-1].get('kind'), log[-1].get('chars'))
    (OUT / f'fetch_log_{start}.json').write_text(json.dumps(log, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
