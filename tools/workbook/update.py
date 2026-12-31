"""Reads the exercise workbook into the site: python3 tools/workbook/update.py <climbasics.xlsm>

Sheet1 is Marc's proposal, "To add" are the exercises from the TalktoFit library, "New climbing" are
new climbing exercises that nobody has approved yet. Columns are found by
their header, so their order does not matter. Needs openpyxl (pip install openpyxl). Only the texts and ids
listed below are copied, with the display name, aliases, group and level if the sheet has them. Animations are
set in app/exercise-animations.json: where the workbook names another one, it is reported and not copied.
Rows whose display name ends in "(duplicate)" are left out.
The columns with the names and e-mail addresses of the authors stay out of the site."""
import hashlib, json, re, shutil, sys
from pathlib import Path
import openpyxl

ROOT = Path(__file__).resolve().parents[2]
APP, PREVIEW = ROOT / 'app', ROOT / 'preview'
TEXTS = ['tag', 'description', 'shortDescription', 'notes', 'requirementTags', 'type', 'muscleGroups']
LIST = APP / 'exercise-animations.json'
norm = lambda t: ' '.join(re.sub(r's\b', '', re.sub(r'[^a-z0-9 ]', ' ', str(t).lower())).split())
key = lambda t: re.sub(r'[^a-z0-9]', '', str(t).lower())
text = lambda v: '' if v is None or str(v).strip().lower() in ('', 'null') else str(v).strip()


def read(sheet):
    """Rows as dicts by header. The header is the first row with a cell called name."""
    rows = list(sheet.iter_rows())
    top = next((i for i, r in enumerate(rows[:20]) if any(key(c.value) == 'name' for c in r if c.value)), None)
    if top is None: sys.exit(f'{sheet.title}: no header row with a "name" column')
    head = [key(c.value) if c.value else None for c in rows[top]]
    for i, r in enumerate(rows[top + 1:], top + 2):
        row = {h: text(c.value) for h, c in zip(head, r) if h}
        if not row.get('name'): continue
        if row.get('displayname', '').lower().endswith('(duplicate)'): continue      # marked in the workbook as a second copy: not on the site
        links = [c.hyperlink.location or '' for c in r if c.hyperlink] + [str(c.value) for c in r if c.value]
        clips = [m.group(1) for t in links for m in [re.search(r'(?:talktofit-3d-exercises/#|^)([a-z0-9]+(?:-[a-z0-9]+)*)(?:/|$)', t)] if m]
        yield i, row, clips


def main(path):
    book = openpyxl.load_workbook(path, data_only=True)
    sheet = lambda name: next((s for s in book if key(s.title) == key(name)), None)
    data = json.loads(LIST.read_text()); site = data['exercises']
    catalog = {c['id']: c for c in json.loads((APP / 'data/catalog.json').read_text())}
    have = {p.name[:-9] for p in (APP / 'data/clips').glob('*-male.bin')}
    before = {id(e): e.get('sources') or (['talktofit'] if e['status'] == 'proposed' else ['marc']) for e in site}
    taken, added, unsure, differs = set(), [], [], []
    LEVELS = ['', 'beginner', 'intermediate', 'advanced']

    def find(row, clips, source):
        """The site's entry for a row: by _id, then by name, then by animation."""
        free = [e for e in site if id(e) not in taken]
        if row.get('id'):
            hit = [e for e in free if e['_id'] == row['id']]
            if hit: return hit[0]
        if row.get('displayname'):
            hit = [e for e in free if source in before[id(e)] and e['displayName'] == row['displayname']]
            if len(hit) == 1: return hit[0]
        names = {norm(n) for n in [row['name'], *row['name'].split(',')]}
        same = [e for e in free if not (e['_id'] and row.get('id')) and source in before[id(e)]]
        full = [e for e in same if e['aliases'] and norm(', '.join(e['aliases'])) == norm(row['name'])]
        hit = full or [e for e in same if {norm(e['displayName']), *map(norm, e['aliases'])} & names]
        if len(hit) > 1: unsure.append(f"{row['name']}: {', '.join(e['displayName'] for e in hit)}")
        if hit: return hit[0]
        return next((e for e in same for a in e['animations'] if a['clip'] in clips), None)

    def use(source, title, rows):
        n = 0
        for i, row, clips in rows:
            e = find(row, clips, source)
            if e is None:
                clip = next((c for c in clips if c in have and c in catalog), None)
                first, *_ = [n.strip() for n in row['name'].split(',')]
                e = dict(_id=None, sheetRow=None, displayName=first, aliases=[n.strip() for n in row['name'].split(',')], category='Other', group='Not grouped yet',
                         groupOrder=len(added) + 1, level=0, status='new', animationMatch='exact' if clip else 'none', holdFrame=None, note='',
                         animations=[dict(clip=clip, muscles=catalog[clip]['muscles'], mistakes=catalog[clip]['mistakes'])] if clip else [])
                site.append(e); before[id(e)] = []; added.append(f'{title} row {i}: {first}')
            taken.add(id(e)); n += 1
            e['sources'] = [source]; e['sheetRow'] = i
            e['_id'] = row.get('id') or None
            e['status'] = 'in-app' if e['_id'] else 'new' if source == 'marc' else 'proposed'
            e['videoId'] = row.get('videoid') or None
            for t in TEXTS: e[t] = row.get(key(t), '')
            if row.get('displayname'): e['displayName'] = row['displayname']
            if 'aliases' in row: e['aliases'] = [a.strip() for a in row['aliases'].split(',') if a.strip()]
            if row.get('category') and row.get('exercisegroup'):
                e['category'], e['group'] = row['category'], row['exercisegroup']
                if not any(g['group'] == e['group'] for g in data['groups']): data['groups'].append(dict(category=e['category'], group=e['group'], purpose=''))
            if row.get('grouporder', '').isdigit(): e['groupOrder'] = int(row['grouporder'])
            if row.get('level', '').lower() in LEVELS[1:]: e['level'] = LEVELS.index(row['level'].lower())
            if 'animationid' in row:
                here = ', '.join(a['clip'] for a in e['animations'])
                if (row['animationid'], row.get('animationmatch')) != (here, e['animationMatch']):
                    differs.append(f"{title} row {i}: {e['displayName']}: workbook {row['animationid'] or '-'} ({row.get('animationmatch')}), site {here or '-'} ({e['animationMatch']})")
        print(f'{title}: {n} exercises')

    if not sheet('Sheet1'): sys.exit('The workbook has no sheet called Sheet1')
    use('marc', 'Sheet1', read(sheet('Sheet1')))
    if sheet('To add'): use('talktofit', 'To add', read(sheet('To add')))
    else: print('No sheet "To add": the TalktoFit exercises stay as they are, without new texts')
    if sheet('New climbing'): use('climbing', 'New climbing', read(sheet('New climbing')))
    else: print('No sheet "New climbing": those exercises stay as they are')
    # Entries that no sheet lists any more leave the site. Without "To add" the TalktoFit ones stay, and without "New climbing" those.
    kept = [s for s, title in (('talktofit', 'To add'), ('climbing', 'New climbing')) if not sheet(title)]
    gone = [e for e in site if id(e) not in taken and not set(kept) & set(before[id(e)])]
    for e in site:
        if id(e) not in taken: e.setdefault('sources', before[id(e)]); e.setdefault('videoId', None); [e.setdefault(t, '') for t in TEXTS]
    data['exercises'] = site = [e for e in site if not any(e is g for g in gone)]
    if any(e['group'] == 'Not grouped yet' for e in site) and not any(g['group'] == 'Not grouped yet' for g in data['groups']):
        data['groups'].append(dict(category='Other', group='Not grouped yet', purpose='New rows of the workbook that still need a group'))
    data['workbook'] = re.sub(r'^[0-9a-f]{8}-(?=climbasics)', '', Path(path).name)

    out = json.dumps(data, ensure_ascii=False)
    LIST.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')
    script = PREVIEW / 'files/exercises.js'; old = script.read_text(); mark = 'window.CLIMB_EXERCISES='
    start = old.index(mark) + len(mark); _, end = json.JSONDecoder().raw_decode(old[start:])
    script.write_text(old[:start] + out + old[start + end:])
    for name in ('page.js', 'page.css'): shutil.copy(APP / name, PREVIEW / 'files' / name)
    # A version after each file name: browsers that keep an old copy load the new one.
    page = (APP / 'index.html').read_text()
    for name in ('page.css', 'page.js', 'climbasics-player.js'):
        version = hashlib.sha256((APP / name).read_bytes()).hexdigest()[:8]
        page = re.sub(rf'{re.escape(name)}(\?v=\w+)?(?=["\'])', f'{name}?v={version}', page)
    (APP / 'index.html').write_text(page)
    page = re.sub(r'\?v=\w+', '', page)
    a, b = page.index('<script src="page.js">'), page.index('</body>')
    page = page[:a] + '<script src="files/exercises.js"></script><script src="files/page.js"></script><script src="files/app.js"></script>\n' + page[b:]
    (PREVIEW / 'index.html').write_text(page.replace('href="page.css"', 'href="files/page.css"'))

    for title, items in (('New, need a group', added), ('Left out, no longer in the workbook', [e['displayName'] for e in gone]), ('More than one match, check', unsure), ("Another animation in the workbook, kept the site's", differs)):
        if items: print(f'{title} ({len(items)}):', *items, sep='\n  ')
    count = lambda f: sum(map(bool, map(f, site)))
    print(f"Total {len(site)}: video {count(lambda e: e['videoId'])}, animation {count(lambda e: e['animations'])}, in the app {count(lambda e: e['_id'])}, "
          f"Marc {count(lambda e: 'marc' in e['sources'])}, TalktoFit {count(lambda e: 'talktofit' in e['sources'])}, new climbing {count(lambda e: 'climbing' in e['sources'])}")


if __name__ == '__main__':
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
