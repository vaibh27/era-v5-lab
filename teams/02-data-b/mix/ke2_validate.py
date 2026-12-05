#!/usr/bin/env python3
"""Validator for the KE2 hi/sa/mr names (R4) and misspellings (R6) lists.

Runs every check over every row and exits 1 if any check fails.
Usage (from the repo root):
  python3 teams/02-data-b/mix/ke2_validate.py teams/02-data-b/mix
Prints one line per check with its failure count, the first few failing lines, and a summary.
Standard library only (Python 3.8+).
"""
import csv, collections, hashlib, os, re, sys, unicodedata as ud
from difflib import SequenceMatcher
from functools import lru_cache

NAMES = 'ke2_names_hi_sa_mr_v1.csv'
MISS = 'ke2_misspell_hi_sa_mr_v1.csv'
MD = 'ke2_names_misspell_hi_sa_mr_v1.md'
DROPPED = 'ke2_names_hi_sa_mr_v1_dropped.tsv'
NAME_COLS = ['name_deva','name_latin','lang','kind','source','source_id','licence','form','checked','wd_class','reader']
MISS_COLS = ['wrong','right','lang','kind','pattern','wrong_count','right_count','source','licence','spot_checked','reader']
READER = {
    'hi': 'Rajiv (rulings + spot check)',
    'sa': 'Rajiv: medium-expert reader (rulings + spot check)',
    'mr': 'unreviewed: needs Marathi reader (19 rows spot-checked)',
}
LANGS = set(READER)
# mr short final forms that are words in their own right (Sanskrit/Hindi forms or another word), so kept as real_word_confusion
MR_SHORT_WORDS = {'राहु', 'संधि', 'जाति'}
# second reader pass (29 Nov 2026): wrong forms that are real words themselves (so the row is a real_word_confusion),
# accepted variant spellings, and surnames/names that collide (dropped like वरूण)
REAL_WRONG = {('hi', 'बाले'), ('sa', 'शर्वेण'), ('mr', 'अस्त'), ('mr', 'क्रू'), ('mr', 'ब्रीच'), ('mr', 'शिटी')}
NOT_A_MISSPELLING = {('hi', 'पर्त'), ('hi', 'दोशी'), ('mr', 'दोशी'), ('mr', 'वरूण')}
# third pass (30 Nov 2026, TSAI re-review): Latin rows that add a word the Devanagari does not have (lang, Q-id, Latin)
ADDED_WORD = {('sa', 'Q181363', 'Brian David Josephson'), ('sa', 'Q10748725', 'Jaya Rudravarman III'), ('sa', 'Q6744038', 'Malladihalli Sri Raghavendra Swamiji'),
              ('sa', 'Q12453744', 'Po Saktiray Daputih'), ('sa', 'Q82122', 'Jean-Baptiste de Lamarck'), ('sa', 'Q3811502', 'Vyasatirtha'),
              ('sa', 'Q188128', 'Alexei Abrikosov'), ('hi', 'Q5065890', 'Ch. Birender Singh'), ('mr', 'Q5065890', 'Ch. Birender Singh'),
              ('hi', 'Q1362153', 'Pu Zoramthanga'), ('mr', 'Q1362153', 'Pu Zoramthanga'), ('mr', 'Q7286301', 'Rajkumari Dubey')}

# ---------- text hygiene ----------
DEVA_OK = re.compile(r'^[ऀ-ॿ\u200c\u200d .\-]+$')   # ZWNJ and ZWJ are kept, as the items' own labels have them (#1225)
LATIN_OK = re.compile(r"^[A-Za-zÀ-ɏ .'\-]+$")
def clean_deva(s):
    s = ud.normalize('NFC', s)
    s = re.sub(r'(?<=[ऀ-ॣ॰-ॿ])।', '.', s)        # danda used as the dot of an initial
    s = re.sub(r'(?<![०-९])०(?![०-९])', '.', s)  # digit zero used as the dot of an initial
    s = re.sub(r'\s+', ' ', s).strip()
    s = re.sub(r'\.\.+', '.', s)
    return s
def clean_latin(s):
    s = ud.normalize('NFC', s)
    s = re.sub(r'\s+', ' ', s).strip()
    s = re.sub(r'\.\.+', '.', s)
    return s
def hygiene_errors(s, deva):
    e = []
    if s != s.strip(): e.append('leading/trailing space')
    if '  ' in s: e.append('double space')
    if re.search(r'\s', s.replace(' ', '')): e.append('tab/newline')
    if ud.normalize('NFC', s) != s: e.append('not NFC')
    if '..' in s: e.append('double dot')
    if deva:
        if '।' in s or '॥' in s: e.append('danda in name')
        if re.search(r'(?<![०-९])०(?![०-९])', s): e.append('० used as a dot')
        if not DEVA_OK.match(s): e.append('non-Devanagari character')
        if re.search(r'[A-Za-z]', s): e.append('Latin letter in Devanagari')
        if re.search(r'\s\.', s): e.append('space before a dot')
    else:
        if not LATIN_OK.match(s): e.append('non-Latin character')
        if re.search(r'\.[A-Z]', s): e.append('no space after a dot')
        if [w for w in s.split(' ') if w[:1].islower() and w not in PARTICLES]: e.append('lowercase word')
    return e

PARTICLES = {'de', 'da', 'van', 'von', 'der', 'bin', 'bint', 'al', 'ki', 'ka', 'ud', 'din', 'ul'}

# ---------- crime / private-person screen ----------
CRIME_DEVA = {'हत्या','हत्याकांड','हत्याकाण्ड','बलात्कार','कांड','काण्ड','प्रकरण','मामला','प्रकरणम्','नरसंहार','हत्याकाण्डम्','अपहरण','खून','हत्याकांडः'}
CRIME_LAT = re.compile(r"\b(murder\w*|killings?|death of|rape|massacre|case|lynching|victims?|kidnapping|hatyakand|assassination of|riots?)\b", re.I)
# people whose English Wikidata description (fetched 29 Nov 2026 for all 9,583 person items) says they were victims of a crime
VICTIM_QIDS = {'Q5619920', 'Q1285597', 'Q4288715'}
# people known mainly for a crime (English Wikidata description: terrorist, gangster, convicted of ..., assassin, rapist,
# serial killer, mafia; read for all person items on 29 Nov 2026; politicians and others merely accused are kept)
CRIME_QIDS = {'Q46536', 'Q4665730', 'Q3630352', 'Q3530243', 'Q4701402', 'Q4777802', 'Q3633026', 'Q4815838', 'Q2872505',
              'Q4838039', 'Q4853135', 'Q4876319', 'Q4919084', 'Q553191', 'Q5639905', 'Q3501481', 'Q5493306', 'Q2546004',
              'Q3528301', 'Q555252', 'Q69573', 'Q5436809', 'Q7421932', 'Q7402690'}
VICTIM_QIDS = VICTIM_QIDS | CRIME_QIDS
def crime(d, l):
    d = d.replace('\u200c', '').replace('\u200d', '')   # a joiner inside a word must not hide a crime word
    return bool(CRIME_DEVA & set(re.split(r'[\s.\-]+', d))) or bool(CRIME_LAT.search(l))

# ---------- place check (offline, from the wd_class column = Wikidata P31 label) ----------
PLACE_RE = re.compile(r'settlement|village|town|city|metropol|constituency|neighbo|suburb|vorort|subdivision|region|territor|\barea\b|mountain|hill|river|stream|watercourse|creek|lake|lagoon|marsh|solonchak|plain|waterfall|glacier|pass\b|valley|cave|cape|desert|wetland|island|gulf|bay|beach|forest|park|refuge|protected|fort|palace|residence|estate|temple|mosque|gurdwara|church|monastery|matha|ashram|stupa|minaret|tower|tomb|mausoleum|dolmen|stepwell|ghat|archaeological|heritage|historic site|religious site|museum|zoo|garden|venue|building|structure|landmark|monument|column|arch\b|road|street|tunnel|station|airport|lighthouse|dam|barrage|reservoir|state of india|sovereign state|union territory|princely state|historical country|municipal|panchayat|cantonment|hamlet|locality|slum|residential|pilgrimage|sacred place|observatory|amusement park|ancient city|geographical|physical location|administrative|census town', re.I)
NOT_PLACE_RE = re.compile(r'architect|style|culture|history|geography|cuisine|\bart\b|music|dance|literature|university|college|school|institut|academ|diocese|archdiocese|statue|sculpture|battle|war\b|siege|murder|massacre|killing|accident|derailment|post office|court|council|society|organi[sz]ation|association|company|business|enterprise|publish|festival|holiday|award|fire\b|election|language|dialect|cattle|breed|power station|refinery|factory|project|scheme|program|party|newspaper|periodical|magazine|film|book|religion|buddhism|jainism|hinduism|deity|team|club|ethnic|caste|tribe|dynasty|event|disaster|proposed|time zone|calendar|board\b|agency|research|library|hospital|bank|broadcast|radio|rapid transit|monorail|railway line|aerial lift|restaurant|shopping|market|congress|convention|protest|ritual|prayer|celebration|population|singer|instrument|cultivar|tree\b|farming|list article|movement|proposition|ministry|committee|governing body|service', re.I)
PLACE_EN = re.compile(r'\b(Province|Plateau|Creek|New|and|Rock|Shelters?|Bk|Lake|Falls|Valley|Hills?|Range|Peak|Island|Bridge|Gate|Garden|Market|Square|Rural|District|Temple|River|University)\b')
# man-made structures (roads, dams, museums, buildings, stations, ...) are not places for R4 (TSAI re-review, 30 Nov 2026)
STRUCTURE_CLASSES = {'road', 'street', 'museum', 'building', 'residential building', 'built structure', 'barrage', 'dam', 'mausoleum',
                     'railway station', 'metro station', 'station located on surface', 'airport', 'amusement park', 'astronomical observatory',
                     'venue', 'official residence', 'tower', 'monument', 'Mughal gardens', 'palace', 'stepwell'}
STRUCTURE_KEEP = {'Q61361674'}   # Shivgad: a hill fort, labelled "built structure" on Wikidata
def is_structure(label, qid=''): return label in STRUCTURE_CLASSES and qid not in STRUCTURE_KEEP
def place_ok(label):
    if not label: return False
    if re.search(r'constituency|municipal', label, re.I): return True
    return bool(PLACE_RE.search(label)) and not NOT_PLACE_RE.search(label)

# ---------- consonant skeletons: does the Latin spell the same words as the Devanagari? ----------
DV = {'क':'k','ख':'k','ग':'g','घ':'g','ङ':'n','च':'c','छ':'c','ज':'j','झ':'j','ञ':'n','ट':'t','ठ':'t','ड':'d','ढ':'d','ण':'n','त':'t','थ':'t','द':'d','ध':'d','न':'n','प':'p','फ':'p','ब':'b','भ':'b','म':'m','य':'y','र':'r','ल':'l','ळ':'l','व':'v','श':'s','ष':'s','स':'s','ह':'h','क़':'k','ख़':'k','ग़':'g','ज़':'j','फ़':'p','ऱ':'r','य़':'y','ं':'n','ँ':'n','ः':'h'}
def dskel(s, rm=0):
    r1, r2 = ('र', 'ड') if rm == 0 else ('ड', 'र')     # ड़/ड can be written d or r in Latin
    s = ud.normalize('NFC', s).replace('ज्ञ', 'G')
    s = ud.normalize('NFD', s).replace('ड़', '\x01').replace('ढ़', '\x01').replace('़', '')
    s = s.replace('ड', r2).replace('ढ', r2).replace('\x01', r1)
    t = ''.join('G' if ch == 'G' else DV[ch] for ch in ud.normalize('NFC', s) if ch in DV or ch == 'G')
    t = re.sub(r'[hy]', '', t)
    return re.sub(r'(.)\1+', r'\1', t)
def lskel(s, mode=0):
    s = ud.normalize('NFKD', s.lower()); s = ''.join(c for c in s if c.isalpha())
    if mode & 1: s = re.sub(r'dny|gy|jn', 'G', s)          # ज्ञ
    if mode & 2: s = re.sub(r'g(?=[ei])', 'j', s)           # George
    if mode & 4: s = re.sub(r'm(?=[^aeiou])', 'n', s)       # anusvara written m
    if mode & 16: s = s.replace('b', 'v')                   # ब/व
    if mode & 8: s = re.sub(r'(?<=[aeiou])[vw](?=[aeiou])', '', s)  # Dawood
    for a, b in [('chh','C'),('sh','s'),('ch','C'),('th','t'),('dh','d'),('bh','b'),('ph','p'),('gh','g'),('jh','j'),('kh','k'),('ck','k'),('w','v'),('z','j'),('q','k'),('f','p'),('x','ks')]:
        s = s.replace(a, b)
    s = re.sub(r'c(?=[eiy])', 's', s); s = s.replace('c', 'k').replace('C', 'c')
    s = re.sub(r'[aeiou]', '', s); s = re.sub(r'[hy]', '', s)
    return re.sub(r'(.)\1+', r'\1', s)
LET = {'a':['ए','अ','ऐ','आ'],'b':['बी'],'c':['सी'],'d':['डी'],'e':['ई','इ'],'f':['एफ','एफ़'],'g':['जी'],'h':['एच','ह'],'i':['आई','आय'],'j':['जे'],'k':['के'],'l':['एल'],'m':['एम'],'n':['एन'],'o':['ओ'],'p':['पी','पि'],'q':['क्यू'],'r':['आर'],'s':['एस'],'t':['टी','टि'],'u':['यू'],'v':['वी','व्ही','वि'],'w':['डब्ल्यू','डब्लू','डबल्यु','डबल्यू','डब्ल्यु'],'x':['एक्स'],'y':['वाई','वाय'],'z':['ज़ेड','जेड']}
def tsim(d, l):
    if len(l) == 1:   # a Latin initial must match a Devanagari initial
        d = d.rstrip('्')
        if d in LET.get(l.lower(), []): return 1.0
        k = dskel(d)
        return 1.0 if len(d) <= 3 and len(k) == 1 and k == lskel(l + 'a')[:1] else 0.0
    best = 0.0
    for mode in range(32):
        b = lskel(l, mode)
        for rm in (0, 1):
            a = dskel(d, rm)
            if not a and not b: return 1.0
            if a and b: best = max(best, SequenceMatcher(None, a, b).ratio())
    return best
TH = 0.66
MERGE_TH = 0.9   # one word against 2-3 joined words must match closely (catches a dropped title such as Baba, Dr., Swami)
def aligned(deva, latin, th=TH):
    """True if the Devanagari and Latin words line up in order (1:1 at sim >= th, or one word against 2-3 joined words at sim >= MERGE_TH)."""
    D = [t for t in re.split(r'[\s.\-॰।]+', ud.normalize('NFC', deva)) if t]
    L = [t for t in re.split(r'[\s.\-]+', latin.replace("'", '').replace('’', '')) if t]
    n, m = len(D), len(L)
    if not n or not m: return False
    @lru_cache(None)
    def f(i, j):
        if i == n and j == m: return True
        for di in (1, 2, 3):
            for dj in (1, 2, 3):
                if (di > 1 and dj > 1) or i + di > n or j + dj > m: continue
                if dj > 1 and any(len(x) == 1 for x in L[j:j+dj]): continue
                if di > 1 and len(L[j]) == 1: continue
                if tsim(''.join(D[i:i+di]), ''.join(L[j:j+dj])) >= (th if di == dj == 1 else MERGE_TH) and f(i + di, j + dj): return True
        return False
    return f(0, 0)

# ---------- regnal numbers ----------
ROM = {r: i for i, r in enumerate('I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX'.split(), 1)}
ORD = {'प्रथम':1,'द्वितीय':2,'तृतीय':3,'चतुर्थ':4,'पञ्चम':5,'पंचम':5,'षष्ठ':6,'सप्तम':7,'अष्टम':8,'नवम':9,'दशम':10,
       'पहिला':1,'पहिली':1,'पहला':1,'दुसरा':2,'दूसरा':2,'दुसरी':2,'तिसरा':3,'तीसरा':3,'तिसरी':3,'चौथा':4,'पाचवा':5,'पाँचवाँ':5,'सहावा':6,'छठा':6,'सातवा':7,'आठवा':8}
DIG = str.maketrans('०१२३४५६७८९', '0123456789')
def deva_nums(s, latin=''):
    lk = {lskel(t) for t in latin.split()}
    out = []
    for t in re.split(r'[\s,\-]+', s):
        t2 = t.translate(DIG)
        if re.fullmatch(r'\d+', t2): out.append(int(t2)); continue
        b = re.sub(r'(ः|म्|ं)$', '', t)
        for w, v in ORD.items():
            if (t == w or b == w) and dskel(w) not in lk: out.append(v); break
    return sorted(out)
def latin_nums(s):
    out = []; toks = s.replace(',', ' ').split()
    for k, t in enumerate(toks):
        if k > 0 and t in ROM and not (t == 'I' and k < len(toks) - 1 and toks[k + 1] not in ('of', 'and')):
            out.append(ROM[t])
        elif re.fullmatch(r'\d+(st|nd|rd|th)?', t): out.append(int(re.match(r'\d+', t).group()))
    return sorted(out)
def regnal_ok(d, l): return deva_nums(d, l) == latin_nums(l)

# ---------- misspelling edit classes (same slips as ke2_misspell.py) ----------
SWAPS = [("़", "", "nukta"), ("ि", "ी", "vowel_length"), ("ु", "ू", "vowel_length"), ("इ", "ई", "vowel_length"),
         ("उ", "ऊ", "vowel_length"), ("श", "ष", "sibilant"), ("ष", "स", "sibilant"), ("श", "स", "sibilant"),
         ("ण", "न", "na_nna"), ("ब", "व", "ba_va"), ("्", "", "halant"), ("ृ", "रि", "ri"), ("ऋ", "रि", "ri")]
def one_slip(a, b):
    """Return the set of slip kinds that turn a into b with one edit."""
    A, B = ud.normalize('NFD', a), ud.normalize('NFD', b); ks = set()
    for x, y, k in SWAPS:
        for p, q in ((x, y), (y, x)):
            if not p: continue
            i = A.find(p)
            while i >= 0:
                if A[:i] + q + A[i + len(p):] == B: ks.add(k)
                i = A.find(p, i + 1)
    return ks

# ---------- runner ----------
class R:
    def __init__(s): s.res = collections.OrderedDict()
    def check(s, name, fails):
        s.res[name] = fails
    def report(s):
        bad = 0
        for name, fails in s.res.items():
            print(f"{'FAIL' if fails else 'ok  '} {name}: {len(fails)}")
            for f in fails[:5]: print('       ', f)
            bad += bool(fails)
        return bad

def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()

def main(d):
    r = R()
    # ===== names =====
    p = os.path.join(d, NAMES)
    rows = list(csv.reader(open(p, encoding='utf-8', newline='')))
    hdr, body = rows[0], rows[1:]
    r.check('names: header', [] if hdr == NAME_COLS else [f'header {hdr}'])
    N = [dict(zip(hdr, x), _l=i + 2) for i, x in enumerate(body)]
    L = lambda x: f"line {x['_l']}: {x.get('name_deva')} | {x.get('name_latin')}"
    r.check('names: column count', [L(x) for x, raw in zip(N, body) if len(raw) != len(hdr)])
    r.check('names: lang/kind/source/licence/form/checked values', [L(x) for x in N if not (
        x['lang'] in LANGS and x['kind'] in ('person', 'place') and x['source'] == 'wikidata' and re.fullmatch(r'Q\d+', x['source_id'])
        and x['licence'] == 'CC0-1.0' and x['form'] in ('main', 'latin_variant', 'deva_variant') and x['checked'] in ('sample', 'sample+spot', 'rule'))])
    r.check('names: reader column matches language (mr = unreviewed)', [L(x) for x in N if x.get('reader') != READER.get(x['lang'])])
    r.check('names: whitespace, danda, ० as dot, script, NFC', [L(x) + ' -> ' + ','.join(hygiene_errors(x['name_deva'], True) + hygiene_errors(x['name_latin'], False))
                                                         for x in N if hygiene_errors(x['name_deva'], True) or hygiene_errors(x['name_latin'], False)])
    c = collections.Counter((x['name_deva'], x['name_latin'], x['lang']) for x in N)
    r.check('names: duplicate pairs', [L(x) for x in N if c[(x['name_deva'], x['name_latin'], x['lang'])] > 1])
    mains = collections.Counter((x['lang'], x['source_id']) for x in N if x['form'] == 'main')
    r.check('names: each item has exactly one main row', [L(x) for x in N if mains[(x['lang'], x['source_id'])] != 1])
    kinds = collections.defaultdict(set)
    for x in N: kinds[(x['lang'], x['source_id'])].add(x['kind'])
    r.check('names: one kind per item', [L(x) for x in N if len(kinds[(x['lang'], x['source_id'])]) > 1])
    r.check('names: entity type (place rows must have a place-like Wikidata P31 class)', [L(x) + f" [{x.get('wd_class')}]" for x in N if x['kind'] == 'place' and not place_ok(x.get('wd_class', ''))])
    r.check('names: person rows have no wd_class', [L(x) for x in N if x['kind'] == 'person' and x.get('wd_class')])
    r.check('names: crime/victim/private-person screen (label words + Wikidata description list)', [L(x) for x in N if crime(x['name_deva'], x['name_latin']) or x['source_id'] in VICTIM_QIDS])
    r.check('names: regnal numbers agree (Devanagari digit/ordinal vs Latin Roman numeral)', [L(x) for x in N if not regnal_ok(x['name_deva'], x['name_latin'])])
    r.check("names: person Latin adds 'of ...' text", [L(x) for x in N if x['kind'] == 'person' and re.search(r'\bof\b', x['name_latin'])])
    r.check('names: place Latin has an English word the Devanagari translates (Province, Plateau, Creek, New, and, ...)', [L(x) for x in N if x['kind'] == 'place' and PLACE_EN.search(x['name_latin'])])
    r.check('names: place rows are not man-made structures (road, dam, museum, building, station, ...)', [L(x) + f" [{x.get('wd_class')}]" for x in N if x['kind'] == 'place' and is_structure(x.get('wd_class', ''), x['source_id'])])
    r.check('names: rows whose Latin adds a word the Devanagari lacks (hand list)', [L(x) for x in N if (x['lang'], x['source_id'], x['name_latin']) in ADDED_WORD])
    r.check('names: extra or translated words (every word must line up)', [L(x) for x in N if not aligned(x['name_deva'], x['name_latin'])])
    def ratio(x):
        a = len(x['name_deva'].replace(' ', '').replace('\u200c', '').replace('\u200d', ''))   # joiners are not letters (#1225)
        b = len(x['name_latin'].replace(' ', ''))
        return b / max(a, 1)
    glued = lambda x: re.search(r'\b[A-Z]{2,4}\b', x['name_latin'])   # glued initials such as 'JRD Tata'
    r.check('names: Latin/Devanagari length ratio in 0.6-2.6 (glued initials exempt)', [L(x) + f' ratio {ratio(x):.2f}' for x in N if not 0.6 <= ratio(x) <= 2.6 and not glued(x)])
    # ===== drop log: no name text for crime / victim / private-person rows =====
    X = list(csv.DictReader(open(os.path.join(d, DROPPED), encoding='utf-8', newline=''), delimiter='\t'))
    r.check('drop log: crime/victim rows keep only Wikidata id and reason (no name text)', [f"line {x['v1_line']}: {x['source_id']}" for x in X
            if (x['reason'].startswith('crime_or_victim') or x['source_id'] in VICTIM_QIDS) and (x['name_deva'] or x['name_latin'])])
    # ===== misspellings =====
    p2 = os.path.join(d, MISS)
    rows2 = list(csv.reader(open(p2, encoding='utf-8', newline='')))
    hdr2, body2 = rows2[0], rows2[1:]
    r.check('misspell: header', [] if hdr2 == MISS_COLS else [f'header {hdr2}'])
    M = [dict(zip(hdr2, x), _l=i + 2) for i, x in enumerate(body2)]
    ML = lambda x: f"line {x['_l']}: {x.get('wrong')} -> {x.get('right')} ({x.get('lang')} {x.get('pattern')})"
    PATS = {'vowel_length', 'nukta', 'sibilant', 'halant', 'ba_va', 'na_nna', 'ri'}
    r.check('misspell: column count', [ML(x) for x, raw in zip(M, body2) if len(raw) != len(hdr2)])
    r.check('misspell: lang/kind/pattern/source/licence/spot values', [ML(x) for x in M if not (
        x['lang'] in LANGS and x['kind'] in ('misspelling', 'real_word_confusion') and x['pattern'] in PATS
        and x['source'] == 'fw2-public word counts (#923)' and x['licence'] == 'ODC-By-1.0' and x['spot_checked'] in ('', 'y'))])
    r.check('misspell: reader column matches language (mr = unreviewed)', [ML(x) for x in M if x.get('reader') != READER.get(x['lang'])])
    r.check('misspell: one Devanagari word each, NFC, no spaces/danda', [ML(x) for x in M if any(
        (not re.fullmatch(r'[ऀ-ॣॱ-ॿ]+', w)) or ud.normalize('NFC', w) != w for w in (x['wrong'], x['right']))])
    r.check('misspell: wrong differs from right', [ML(x) for x in M if x['wrong'] == x['right']])
    c2 = collections.Counter((x['wrong'], x['right'], x['lang']) for x in M)
    r.check('misspell: duplicate pairs', [ML(x) for x in M if c2[(x['wrong'], x['right'], x['lang'])] > 1])
    r.check('misspell: pattern matches the actual one-slip edit', [ML(x) + f' edit={sorted(one_slip(x["wrong"], x["right"]))}' for x in M if x['pattern'] not in one_slip(x['wrong'], x['right'])])
    r.check('misspell: counts are integers and right > wrong for misspellings', [ML(x) for x in M if not (x['wrong_count'].isdigit() and x['right_count'].isdigit()) or (x['kind'] == 'misspelling' and int(x['right_count']) <= int(x['wrong_count']))])
    rights = collections.defaultdict(set)
    for x in M: rights[x['lang']].add(x['right'])
    r.check('misspell: both sides real words (wrong also a right form) => real_word_confusion', [ML(x) for x in M if x['wrong'] in rights[x['lang']] and x['kind'] != 'real_word_confusion'])
    r.check('misspell: reader rulings (real-word wrong forms tagged real_word_confusion; accepted variants and names absent)', [ML(x) for x in M if ((x['lang'], x['wrong']) in REAL_WRONG and x['kind'] != 'real_word_confusion') or (x['lang'], x['wrong']) in NOT_A_MISSPELLING])
    pr = collections.Counter((x['lang'], x['right']) for x in M)
    r.check('misspell: at most 2 rows per right word', [ML(x) for x in M if pr[(x['lang'], x['right'])] > 2])
    # Marathi coverage: every mr row carries the Marathi reader flag (checked above); report mr rules
    mr = [x for x in M if x['lang'] == 'mr']
    mr_nn = [x for x in mr if x['pattern'] == 'na_nna']
    mr_fin = [x for x in mr if x['pattern'] == 'vowel_length' and x['wrong'][-1:] in 'िु' and x['right'][-1:] in 'ीू' and x['wrong'][:-1] == x['right'][:-1]]
    r.check('misspell: mr ण/न rows are ण/न edits', [ML(x) for x in mr_nn if 'na_nna' not in one_slip(x['wrong'], x['right'])])
    r.check('misspell: mr final short u/i (चालु for चालू) is a misspelling unless the short form is its own word', [ML(x) for x in mr_fin if x['kind'] != 'misspelling' and x['wrong'] not in MR_SHORT_WORDS])
    r.check('misspell: mr rows keep the ण/न and final u/i rulings (no other mr pattern rows hide them)', [ML(x) for x in mr if x['pattern'] not in ('na_nna', 'vowel_length') and ({'na_nna'} & one_slip(x['wrong'], x['right']))])
    # ===== md tables must match the files =====
    md = open(os.path.join(d, MD), encoding='utf-8').read()
    fails = []
    for fn, n in ((NAMES, len(N)), (MISS, len(M))):
        m = re.search(r'\| `' + re.escape(fn) + r'` \| ([\d,]+) \| `([0-9a-f]{64})` \|', md)
        if not m: fails.append(f'{fn}: no row in md Files table'); continue
        if int(m.group(1).replace(',', '')) != n: fails.append(f'{fn}: md says {m.group(1)} rows, file has {n}')
        if m.group(2) != sha(os.path.join(d, fn)): fails.append(f'{fn}: md sha differs from file sha')
    for lang in sorted(LANGS):
        z = [x for x in N if x['lang'] == lang]
        want = [sum(x['form'] == 'main' for x in z), sum(x['form'] == 'main' and x['kind'] == 'person' for x in z),
                sum(x['form'] == 'main' and x['kind'] == 'place' for x in z), sum(x['form'] == 'latin_variant' for x in z), sum(x['form'] == 'deva_variant' for x in z)]
        m = re.search(r'^\| ' + lang + r' \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \|$', md, re.M)
        got = [int(g.replace(',', '')) for g in m.groups()] if m else None
        if got != want: fails.append(f'names table {lang}: md {got} file {want}')
        zm = [x for x in M if x['lang'] == lang]
        want2 = [sum(x['kind'] == 'misspelling' for x in zm), sum(x['kind'] == 'real_word_confusion' for x in zm)]
        m = re.search(r'^\| ' + lang + r' \| ([\d,]+) \| ([\d,]+) \|$', md, re.M)
        got2 = [int(g.replace(',', '')) for g in m.groups()] if m else None
        if got2 != want2: fails.append(f'misspell table {lang}: md {got2} file {want2}')
        for pat in sorted(PATS):
            k = sum(x['pattern'] == pat for x in zm)
            m = re.search(r'^\| ' + lang + r' \| ' + pat + r' \| (\d+) \|$', md, re.M)
            if k and (not m or int(m.group(1)) != k): fails.append(f'pattern table {lang} {pat}: md {m.group(1) if m else None} file {k}')
    r.check('md: row counts, shas and tables match the files', fails)
    bad = r.report()
    print('---')
    print(f'names rows {len(N)} (' + ', '.join(f"{l} {sum(x['lang'] == l for x in N)}" for l in sorted(LANGS)) + f'); misspell rows {len(M)}')
    pc = collections.Counter((x['lang'], x['pattern']) for x in M)
    print('misspell per pattern: ' + '; '.join(f'{l}: ' + ', '.join(f'{p} {pc[(l, p)]}' for p in sorted(PATS) if pc[(l, p)]) for l in sorted(LANGS)))
    print(f'mr: {len(mr)} misspell rows, {len(mr_nn)} ण/न, {len(mr_fin)} final short u/i; all {len([x for x in N if x["lang"] == "mr"])} mr names + {len(mr)} mr misspell rows flagged "{READER["mr"]}"')
    print(f'checks failed: {bad} of {len(r.res)}')
    return 1 if bad else 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))))
