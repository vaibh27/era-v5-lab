#!/usr/bin/env python3
"""ke2_names_bn.py - KE2 (Team 4) data request R4, Bengali: names with a Bengali-script and a Latin spelling.

Sources
  1. Wikidata (CC0 1.0): items that have a Bengali Wikipedia article, a Bengali label and an English label.
       person = P31 Q5
       org    = P31 is one of ORG_CLASSES (one query per class; one big query times out on the public endpoint)
       place  = has P625 (coordinates) and is neither a person nor an org
     The Latin spelling is the item's English label. region = "in_bd" when the item's P27 (citizenship) or P17
     (country) is India, Bangladesh or British Raj, else "other".
  2. Aksharantar (ai4bharat/Aksharantar @ AKSHARANTAR_REV, ben.zip): word-level spelling pairs that Aksharantar mined
     from Wikidata labels (source "Wikidata", train + valid splits), Bengali word + Latin spelling, e.g. a surname.
     A seeded sample of AK_SAMPLE pairs. Not used: the AK-NEI / AK-NEF named-entity pairs, which sit only in the TEST
     split (Aksharantar's transliteration benchmark) and include ordinary words.
  The Wikidata English label is the entity's name in English: for people it is usually a spelling of the Bengali
  form (sometimes with more name parts), for orgs and places it is often a translation. Use the Aksharantar rows when
  a true spelling pair is needed.

Output CSV columns: KE2's six (name,lang,script,type,source,licence), then
  id               links the spellings of one entity (Wikidata QID, or <split>:<Aksharantar unique_identifier>)
  sitelinks        Wikidata sitelink count (how well known the entity is); blank for Aksharantar
  region           in_bd / other (Wikidata); blank for Aksharantar
  count_bn_sample  how often the Bengali form occurs as whole words in the two bn raw packs of sample v0
                   (ind-bn-fw2, ind-bn-sangraha-v), so KE2 can pick seen and unseen names; blank on Latin rows
  latin_is_spelling  "false" when the Latin form holds a generic English word that the Bengali form translates (see
                   GENERIC and latin_is_spelling()), else "true"; the same value on both rows of an entity or pair.
                   KE2 keeps only the "true" rows when it needs spelling pairs.
  lang/script: bn/Beng for the Bengali form, en/Latn for Wikidata's English label, bn/Latn for Aksharantar's
  Latin spelling. type: person / place / org / event (Wikidata), name_word (Aksharantar). event = a Wikidata item
  that the place query returned but that is an occurrence (war, battle, attack, festival; see event_query()); the
  retag happens after the sampling, so no name changes.
  licence: CC0-1.0 for Wikidata; "CC0-1.0 (inferred)" for Aksharantar (its card does not name its Wikidata pairs).

Filters: labels are NFC with single spaces. A Bengali form is kept only if every letter is in the Bengali block, it
has no ৰ / ৱ (Assamese letters), no digit and no "(...)" disambiguator; a Latin form only if its letters are Latin
(the modifier letters ʻ ʼ ʾ ʿ allowed) and it has no "(...)". Aksharantar pairs need at least 2 Bengali letters and
2 Latin characters (drops misaligned pairs such as ব / b).

Checks and drops (new in the checked file that follows commit f60fdc9; see ke2_names_bn_v1.md, "Versions"): after the sampling, every pair (both rows) that fails one of the checks of
ke2_names_bn_checks.py is dropped, and no pair is drawn to replace it: translated word (latin_is_spelling false), words
that do not line up, text hygiene, length ratio, person " of " text, regnal number, duplicate (the later of two pairs with the same forms), a place row whose Wikidata
class is not a place (educational institution, language, station, museum, building, road, ...), a crime event, a person
known mainly for a crime, an organisation described as a militant or armed group. The place, crime and person checks read the Wikidata P31 classes and the English description of
each of the 5,000 entities (QLever, 200 ids per query, cached under --screen-cache). The drops are listed in --dropped
(qid, type, reason; no name text at all). latin_is_spelling stays as a column (every kept row is "true") so the schema is
the same as before.

Word rule for count_bn_sample: the split regex of teams/02-data-b/mix/word_cost.py in #923 (whitespace, Unicode
punctuation P* and symbols S*; ZWJ/ZWNJ stay inside a word), after NFC (never NFKC).

Wikidata is live, so the query results are cached as JSON under --cache (with their sha256 in the summary); a rerun
with the same cache rebuilds the same CSV byte for byte.

Usage
  python ke2_names_bn.py --cache out/ke2_names_bn --screen-cache out/ke2_names_bn_screen --review-cache out/ke2_names_bn_review \
      --aksharantar-zip ben.zip \
      --bn-parts ind-bn-fw2/part-00000.parquet ind-bn-sangraha-v/part-00000.parquet \
      --out ke2_names_bn_v1.csv --dropped ke2_names_bn_v1_dropped.csv --summary ke2_names_bn_v1.json
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import random
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import regex

import ke2_names_bn_checks as checks

ENDPOINT = "https://query.wikidata.org/sparql"
QLEVER = "https://qlever.dev/api/wikidata"             # QLever's copy of Wikidata: the event query runs there
USER_AGENT = "era-v5-lab-data-b/0.1 (course project; python urllib)"
AKSHARANTAR_REV = "e418c1fc928d9f5393af33268472cf20c1891be8"
BN_WIKI = "<https://bn.wikipedia.org/>"
REGION_QIDS = "wd:Q668 wd:Q902 wd:Q129286"          # India, Bangladesh, British Raj
ORG_CLASSES = {
    "Q43229": "organization", "Q4830453": "business", "Q3918": "university", "Q7278": "political party",
    "Q891723": "public company", "Q2385804": "educational institution", "Q875538": "public university",
    "Q902104": "private university", "Q327333": "government agency", "Q163740": "nonprofit organization",
    "Q476028": "association football club", "Q11032": "newspaper", "Q1110794": "daily newspaper",
    "Q783794": "company", "Q31855": "research institute", "Q1664720": "institute", "Q3914": "school",
    "Q9826": "high school", "Q46970": "airline", "Q215380": "musical group", "Q2001305": "television channel",
}
SAMPLE = {"person": 2000, "place": 2000, "org": 1000}   # entities per type; up to half from region in_bd
AK_SAMPLE = 3000                                        # Aksharantar Wikidata-mined pairs
AK_LICENCE = "CC0-1.0 (inferred)"                       # the card does not name the Wikidata-mined pairs; see the md
SEED = 20261129

SPLIT = regex.compile(r"[\s\p{P}\p{S}]+")
LETTER = regex.compile(r"[\p{L}\p{M}]")
BENGALI_BLOCK = (0x0980, 0x09FF)
ASSAMESE_ONLY = {"\u09f0", "\u09f1"}                  # ৰ ৱ: in the Bengali block, but Assamese letters
ZW = {"\u200c", "\u200d"}
LATIN_MODIFIERS = {"\u02bb", "\u02bc", "\u02be", "\u02bf"}   # ʻ ʼ ʾ ʿ (transliterated Arabic, Hawaiian names)


def label_query(where):
    return f"""SELECT ?item ?bn ?en ?sl WHERE {{
 {where}
 ?a schema:about ?item; schema:isPartOf {BN_WIKI}.
 ?item wikibase:sitelinks ?sl; rdfs:label ?bn. FILTER(LANG(?bn) = "bn")
 ?item rdfs:label ?en. FILTER(LANG(?en) = "en")
}}"""


def region_query(prop):
    return f"""SELECT DISTINCT ?item WHERE {{
 VALUES ?c {{ {REGION_QIDS} }}
 ?item wdt:{prop} ?c.
 ?a schema:about ?item; schema:isPartOf {BN_WIKI}.
}}"""


# Classes that make an item a structure, a line or a style, not an event, although Wikidata's class tree puts them
# under "occurrence" (Q1190554): architectural structure, building, rapid transit (system and line), bazaar, town
# panchayat, proposed tower, art movement, museum.
NOT_EVENT = "wd:Q811979 wd:Q41176 wd:Q5503 wd:Q15079663 wd:Q219760 wd:Q7130304 wd:Q124835105 wd:Q968159 wd:Q33506"


def event_query():
    """Items with coordinates and a bn.wikipedia article that are an occurrence and not a structure (run on QLever)."""
    return f"""PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX schema: <http://schema.org/>
SELECT DISTINCT ?item WHERE {{
 ?item wdt:P625 ?coord. FILTER NOT EXISTS {{ ?item wdt:P31 wd:Q5 }}
 ?a schema:about ?item; schema:isPartOf {BN_WIKI}.
 ?item wdt:P31/wdt:P279* wd:Q1190554.
 FILTER NOT EXISTS {{ ?item wdt:P31/wdt:P279* ?s. VALUES ?s {{ {NOT_EVENT} }} }}
}}"""


# Generic English words (a plural is reduced to the singular before the lookup) with the Bengali words that translate them. A
# Latin form with such a word AND a Bengali form that holds one of its Bengali words is a translation, not a
# spelling: White Horse Temple / শুভ্রাশ্ব মন্দির. A word that Bengali spells out (station / স্টেশন, club / ক্লাব,
# bank / ব্যাংক, union / ইউনিয়ন, stadium / স্টেডিয়াম, park / পার্ক) is not listed: its pair is a spelling.
_G = {
    "temple": "মন্দির", "mosque": "মসজিদ", "church": "গির্জা গীর্জা", "tomb": "সমাধি কবর",
    "mausoleum": "সমাধিসৌধ", "cemetery": "কবরস্থান", "palace": "প্রাসাদ", "fort": "দুর্গ", "castle": "দুর্গ",
    "university": "বিশ্ববিদ্যালয়", "college": "মহাবিদ্যালয়", "school": "বিদ্যালয়", "institute": "প্রতিষ্ঠান শিক্ষালয়",
    "council": "পরিষদ", "party": "দল", "association": "সমিতি সংঘ", "society": "সমিতি", "hospital": "হাসপাতাল",
    "library": "গ্রন্থাগার পাঠাগার", "museum": "জাদুঘর সংগ্রহালয়", "court": "আদালত", "prison": "কারাগার",
    "airport": "বিমানবন্দর", "port": "বন্দর", "harbour": "বন্দর", "bridge": "সেতু", "tunnel": "সুড়ঙ্গ",
    "dam": "বাঁধ", "canal": "খাল", "lighthouse": "বাতিঘর", "gate": "তোরণ ফটক", "building": "ভবন",
    "memorial": "স্মৃতিসৌধ স্মারক", "monument": "স্মৃতিস্তম্ভ", "square": "চত্বর", "market": "বাজার",
    "garden": "বাগান উদ্যান", "zoo": "চিড়িয়াখানা", "sanctuary": "অভয়ারণ্য", "forest": "বন", "reservoir": "জলাধার",
    "river": "নদী", "lake": "হ্রদ", "sea": "সাগর সমুদ্র", "ocean": "মহাসাগর", "bay": "উপসাগর", "gulf": "উপসাগর",
    "island": "দ্বীপ দ্বীপপুঞ্জ", "peninsula": "উপদ্বীপ", "mountain": "পর্বত পাহাড় পর্বতমালা", "mount": "পর্বত পাহাড়",
    "valley": "উপত্যকা", "fall": "জলপ্রপাত", "waterfall": "জলপ্রপাত", "desert": "মরুভূমি",
    "district": "জেলা", "province": "প্রদেশ", "state": "রাজ্য রাষ্ট্র", "municipality": "পৌরসভা",
    "city": "শহর নগর", "town": "শহর", "village": "গ্রাম", "division": "বিভাগ", "region": "অঞ্চল",
    "constituency": "কেন্দ্র নির্বাচনী",
    "war": "যুদ্ধ গৃহযুদ্ধ", "battle": "যুদ্ধ আক্রমণ", "siege": "অবরোধ বিজয়", "conquest": "বিজয়",
    "campaign": "অভিযান যুদ্ধ", "sack": "লুণ্ঠন",
    "invasion": "আক্রমণ অভিযান", "operation": "অভিযান", "offensive": "আক্রমণ", "massacre": "হত্যাকাণ্ড গণহত্যা",
    "attack": "হামলা আক্রমণ", "bombing": "বিস্ফোরণ হামলা", "shooting": "গুলি গুলিবর্ষণ",
    "assassination": "হত্যা হত্যাকাণ্ড", "killing": "হত্যা হত্যাকাণ্ড", "death": "মৃত্যু হত্যাকাণ্ড",
    "festival": "উৎসব", "fair": "মেলা পুস্তকমেলা", "agreement": "চুক্তি",
    "declaration": "ঘোষণা",
    "national": "জাতীয়", "international": "আন্তর্জাতিক", "government": "সরকারি সরকার", "central": "কেন্দ্রীয়",
    "high": "উচ্চ", "girl": "বালিকা", "boy": "বালক", "woman": "মহিলা নারী", "science": "বিজ্ঞান",
    "technology": "প্রযুক্তি", "agricultural": "কৃষি", "education": "শিক্ষা", "educational": "শিক্ষা",
    "research": "গবেষণা", "development": "উন্নয়ন", "welfare": "কল্যাণ", "royal": "রাজকীয়", "great": "মহান",
    "new": "নতুন নূতন", "old": "পুরাতন পুরনো", "north": "উত্তর", "south": "দক্ষিণ", "east": "পূর্ব", "west": "পশ্চিম",
    "geography": "ভূগোল", "team": "দল", "nuclear": "পারমাণবিক পরমাণু", "power": "বিদ্যুৎ", "plant": "কেন্দ্র",
    "authority": "কর্তৃপক্ষ", "department": "বিভাগ", "empire": "সাম্রাজ্য", "republic": "প্রজাতন্ত্র",
    "movement": "আন্দোলন", "corporation": "নিগম", "kingdom": "রাজ্য রাজ্যের", "ministry": "মন্ত্রণালয়",
    "board": "পর্ষদ", "revolutionary": "বিপ্লবী", "democratic": "গণতান্ত্রিক", "socialist": "সমাজতান্ত্রিক",
    "labour": "শ্রমিক", "cooperative": "সমবায়", "daily": "দৈনিক", "weekly": "সাপ্তাহিক", "youth": "যুব",
    "health": "স্বাস্থ্য", "environment": "পরিবেশ", "engineering": "প্রকৌশল", "law": "আইন", "culture": "সংস্কৃতি",
    "literature": "সাহিত্য", "history": "ইতিহাস", "sport": "ক্রীড়া", "hill": "পাহাড় টিলা", "monastery": "মঠ",
    "red": "লাল", "blue": "নীল", "white": "সাদা শুভ্র", "black": "কালো", "green": "সবুজ", "golden": "সোনালি স্বর্ণ",
}
GENERIC = {en: tuple(bn.split()) for en, bn in _G.items()}
BN_SUFFIXES = ("", "র", "ের", "ে", "য়", "য়ের", "তে", "কে", "ও")   # case endings a Bengali word may carry
COMPOUND_END = {"মন্দির", "মসজিদ", "যুদ্ধ"}            # these also count at the end of a compound: কালীমন্দির, শিবমন্দির
NOT_PLURAL = {"news"}                                  # "news" is not the plural of "new"
IRREGULAR = {"women": "woman", "men": "man", "children": "child"}


def _singulars(t):
    """The word itself and its possible singulars: women -> woman, universities -> university, churches -> church,
    mosques -> mosque."""
    out = [t]
    if t in IRREGULAR:
        out.append(IRREGULAR[t])
    elif t not in NOT_PLURAL:
        if t.endswith("ies"):
            out.append(t[:-3] + "y")
        if t.endswith("es"):
            out.append(t[:-2])
        if t.endswith("s"):
            out.append(t[:-1])
    return out


def _latin_generic(en):
    out = []
    for t in regex.findall(r"[a-z]+", en.lower()):
        for k in _singulars(t):
            if k in GENERIC:
                out.append(k)
                break
    return out


def latin_is_spelling(bn, en):
    """False when the Latin form holds a generic English word (GENERIC) whose Bengali word is in the Bengali form."""
    bn_words = set(w for w in SPLIT.split(unicodedata.normalize("NFC", bn)) if w)
    for g in _latin_generic(en):
        for stem in GENERIC[g]:
            if stem in COMPOUND_END:
                if any(w.endswith(stem + suf) for w in bn_words for suf in BN_SUFFIXES):
                    return False
            elif any(stem + suf in bn_words for suf in BN_SUFFIXES):
                return False
    return True


def queries():
    q = {"person": label_query("?item wdt:P31 wd:Q5."),
         "place": label_query("?item wdt:P625 ?coord. FILTER NOT EXISTS { ?item wdt:P31 wd:Q5 }"),
         "region_P27": region_query("P27"),
         "region_P17": region_query("P17")}
    for qid in ORG_CLASSES:
        q[f"org_{qid}"] = label_query(f"?item wdt:P31 wd:{qid}.")
    q["event_Q1190554"] = event_query()
    return q


def run_query(text, tries=4, endpoint=ENDPOINT):
    data = urllib.parse.urlencode({"query": text}).encode()
    req = urllib.request.Request(endpoint, data=data, headers={
        "User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if k == tries - 1:
                raise
            wait = 15 * (k + 1)
            print(f"  retry in {wait}s after {e}")
            time.sleep(wait)


def cached(cache, name, text, endpoint=ENDPOINT):
    path = cache / f"{name}.json"
    if not path.exists():
        t = time.time()
        raw = run_query(text, endpoint=endpoint)
        path.write_bytes(raw)
        print(f"  {name}: fetched in {time.time() - t:.1f}s")
        time.sleep(2)                                   # be gentle with the public endpoint
    raw = path.read_bytes()
    return json.loads(raw)["results"]["bindings"], hashlib.sha256(raw).hexdigest()


def clean(s):
    """NFC and single spaces (some Wikidata labels hold a double space)."""
    return " ".join(unicodedata.normalize("NFC", s).split())


def is_bengali_name(s):
    if not s or "(" in s or any(c.isdigit() for c in s) or any(c in ASSAMESE_ONLY for c in s):
        return False
    has = False
    for ch in s:
        o = ord(ch)
        if BENGALI_BLOCK[0] <= o <= BENGALI_BLOCK[1]:
            has = True
        elif ch in ZW:
            continue
        elif LETTER.match(ch):
            return False                                # a letter from another script
    return has


def is_latin_name(s):
    if not s or "(" in s:
        return False
    letters = [c for c in s if LETTER.match(c) and c not in LATIN_MODIFIERS]
    return bool(letters) and all("LATIN" in unicodedata.name(c, "") for c in letters if c.isalpha())


def words(text):
    return [w for w in SPLIT.split(unicodedata.normalize("NFC", text)) if w]


def count_in_parts(names, parts):
    """Whole-word occurrences of each name (a word sequence) in the parquet parts' text column."""
    targets = collections.defaultdict(set)
    for n in names:
        w = tuple(words(n))
        if w:
            targets[w[0]].add(w)
    maxlen = max((len(w) for ws in targets.values() for w in ws), default=1)
    counts = collections.Counter()
    for p in parts:
        for text in pq.read_table(p, columns=["text"]).column("text").to_pylist():
            ws = words(text or "")
            for i, w in enumerate(ws):
                cands = targets.get(w)
                if not cands:
                    continue
                for L in range(1, min(maxlen, len(ws) - i) + 1):   # never read past the document's end
                    seq = tuple(ws[i:i + L])
                    if seq in cands:
                        counts[seq] += 1
    return {n: counts[tuple(words(n))] for n in names}


def wikidata_entities(cache):
    shas, by_type = {}, {}
    drops = collections.Counter()                       # distinct QIDs whose labels fail a filter, per reason
    q = queries()
    region = set()
    for name in ("region_P27", "region_P17"):
        rows, shas[name] = cached(cache, name, q[name])
        region |= {r["item"]["value"].rsplit("/", 1)[1] for r in rows}

    def collect(rows):
        out = {}
        for r in rows:
            qid = r["item"]["value"].rsplit("/", 1)[1]
            bn, en = clean(r["bn"]["value"]), clean(r["en"]["value"])
            if is_bengali_name(bn) and is_latin_name(en):
                out[qid] = (bn, en, int(r["sl"]["value"]))
            else:
                bad[qid] = "bengali label" if not is_bengali_name(bn) else "english label"
        return out

    bad = {}

    rows, shas["person"] = cached(cache, "person", q["person"])
    by_type["person"] = collect(rows)
    org = {}
    for qid in ORG_CLASSES:
        rows, shas[f"org_{qid}"] = cached(cache, f"org_{qid}", q[f"org_{qid}"])
        org.update(collect(rows))
    by_type["org"] = {k: v for k, v in org.items() if k not in by_type["person"]}
    rows, shas["place"] = cached(cache, "place", q["place"])
    by_type["place"] = {k: v for k, v in collect(rows).items() if k not in by_type["org"]}
    kept = set().union(*by_type.values())
    drops.update(reason for qid, reason in bad.items() if qid not in kept)
    rows, shas["event_Q1190554"] = cached(cache, "event_Q1190554", q["event_Q1190554"], QLEVER)
    events = {r["item"]["value"].rsplit("/", 1)[1] for r in rows}
    return by_type, region, shas, dict(sorted(drops.items())), events


SCREEN_BATCH = 200          # ids per query (a combined query over all classes of the pool times out)
PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX schema: <http://schema.org/>
"""


def p31_query(batch):
    """The P31 (instance of) classes, with their English labels, and the English description of each item (QLever)."""
    ids = " ".join("wd:" + q for q in batch)
    return PREFIXES + f"""SELECT ?item ?c ?cl ?d WHERE {{ VALUES ?item {{ {ids} }}
 OPTIONAL {{ ?item wdt:P31 ?c. ?c rdfs:label ?cl. FILTER(LANG(?cl) = "en") }}
 OPTIONAL {{ ?item schema:description ?d. FILTER(LANG(?d) = "en") }} }}"""


def wikidata_screen(cache, ids):
    """qid -> {"classes": [P31 labels, in answer order], "desc": English description or ""}, and the answers' sha256."""
    ids = sorted(ids, key=lambda q: int(q[1:]))
    wd, shas = {}, {}
    for k in range(0, len(ids), SCREEN_BATCH):
        name = f"p31_{k // SCREEN_BATCH:03d}"
        rows, shas[name] = cached(cache, name, p31_query(ids[k:k + SCREEN_BATCH]), QLEVER)
        for b in rows:
            e = wd.setdefault(b["item"]["value"].rsplit("/", 1)[1], {"classes": [], "desc": "", "qids": []})
            if "cl" in b and b["cl"]["value"] not in e["classes"]:
                e["classes"].append(b["cl"]["value"])
            if "c" in b and b["c"]["value"].rsplit("/", 1)[1] not in e["qids"]:
                e["qids"].append(b["c"]["value"].rsplit("/", 1)[1])
            if "d" in b:
                e["desc"] = b["d"]["value"]
    missing = [q for q in ids if q not in wd]
    if missing:
        raise SystemExit(f"{len(missing)} ids missing from the screen answers, e.g. {missing[:3]}")
    return wd, shas


REVIEW_BATCH = 200
MANNER_ROOTS = "wd:Q149086 wd:Q132821 wd:Q8454"     # homicide, murder, capital punishment
SUICIDE_ROOT = "wd:Q10737"                          # suicide (TSAI, 2 Dec, to match the #978 ruling)
LABEL_BATCH = 50                                    # wbgetentities takes 50 ids per call
WB_API = "https://www.wikidata.org/w/api.php"
JOINERS = "\u200c\u200d"


def batch_name(prefix, batch, query=""):
    """The cache file name of a batch: the prefix and a hash of its ids (and of the query text, when there is one), so a file is
    never read for another batch of ids or for an older version of the query."""
    return f"{prefix}_{hashlib.sha256((' '.join(batch) + query).encode()).hexdigest()[:12]}"


def person_query(batch):
    """For each person: the manner of death (P1196) when it is homicide, murder, capital punishment or a subclass of one of them,
    or suicide or a subclass of it (kind P1196-suicide), every conviction (P1399) and every killer (P157). TSAI's review of 2 Dec: the description screen alone missed these (QLever)."""
    ids = " ".join("wd:" + q for q in batch)
    return PREFIXES + f"""SELECT DISTINCT ?item ?kind ?v WHERE {{ VALUES ?item {{ {ids} }}
 {{ ?item wdt:P1196 ?v. ?v wdt:P279* ?r. VALUES ?r {{ {MANNER_ROOTS} }} BIND("P1196" AS ?kind) }}
 UNION {{ ?item wdt:P1196 ?v. ?v wdt:P279* {SUICIDE_ROOT}. BIND("P1196-suicide" AS ?kind) }}
 UNION {{ ?item wdt:P1399 ?v. BIND("P1399" AS ?kind) }}
 UNION {{ ?item wdt:P157 ?v. BIND("P157" AS ?kind) }} }}"""


def closure_query(batch):
    """For each place: the structure classes (NOT_PLACE_QIDS, as #972 does, but without Q811979 built structure, whose subclass tree
    also holds parks and gardens) that the item reaches through P31/P279*, not only the direct P31 (a thana reaches building this
    way; QLever)."""
    ids = " ".join("wd:" + q for q in batch)
    sq = " ".join("wd:" + q for q in sorted(checks.NOT_PLACE_QIDS - {"Q811979"}))   # not built structure: its closure holds parks and gardens
    return PREFIXES + f"""SELECT DISTINCT ?item ?s WHERE {{ VALUES ?item {{ {ids} }}
 ?item wdt:P31/wdt:P279* ?s. VALUES ?s {{ {sq} }} }}"""


def wikidata_review(cache, person_ids, place_ids, wd):
    """Fetch (or read) the person and closure answers and merge them into wd; returns the sha256 of each answer file."""
    shas = {}
    for prefix, ids, qf in (("person", sorted(person_ids, key=lambda q: int(q[1:])), person_query),
                            ("closure", sorted(place_ids, key=lambda q: int(q[1:])), closure_query)):
        for k in range(0, len(ids), REVIEW_BATCH):
            query = qf(ids[k:k + REVIEW_BATCH])
            name = batch_name(prefix, ids[k:k + REVIEW_BATCH], query)
            rows, shas[name] = cached(cache, name, query, QLEVER)
            checks.add_review_rows(wd, rows)
    return shas


def fetch_labels(ids, tries=4):
    url = WB_API + "?" + urllib.parse.urlencode({"action": "wbgetentities", "ids": "|".join(ids), "props": "labels",
                                                 "languages": "bn|en", "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


def wikidata_labels(cache, ids):
    """qid -> {"bn": label or None, "en": label or None} from wbgetentities, 50 ids per call, cached as labels_NNN.json. The items' own
    labels keep U+200C and U+200D, which the SPARQL endpoints drop (Shankar's review of 2 Dec)."""
    ids = sorted(ids, key=lambda q: int(q[1:]))
    out, shas = {}, {}
    for k in range(0, len(ids), LABEL_BATCH):
        batch = ids[k:k + LABEL_BATCH]
        name = batch_name("labels", batch)                  # keyed by the ids of the batch, not by its number
        path = cache / f"{name}.json"
        if not path.exists():
            path.write_bytes(fetch_labels(batch))
            time.sleep(1)
        raw = path.read_bytes()
        shas[name] = hashlib.sha256(raw).hexdigest()
        for q, e in json.loads(raw).get("entities", {}).items():
            if "missing" in e:                              # no such item (any more): it stays absent, and the build stops below
                continue
            labs = e.get("labels", {})
            out[q] = {lg: (labs[lg]["value"] if lg in labs else None) for lg in ("bn", "en")}
    absent = [q for q in ids if q not in out]
    if absent:
        raise SystemExit(f"{len(absent)} kept ids have no entity in the label cache, e.g. {absent[:5]}")
    return out, shas


def restore_joiners(sparql_label, wb_label):
    """The label to keep and why: "same" (equal), "joiner" (the wbgetentities label differs only by U+200C/U+200D, so it is taken),
    "other" (any other difference, not changed) or "missing" (no wbgetentities label). Both labels are cleaned (NFC, single spaces)
    first; NFKC is never used."""
    if wb_label is None:
        return sparql_label, "missing"
    wb = clean(wb_label)
    if wb == sparql_label:
        return sparql_label, "same"
    strip = lambda t: "".join(c for c in t if c not in JOINERS)
    if strip(wb) == strip(sparql_label):
        return wb, "joiner"
    return sparql_label, "other"


def sample_entities(by_type, region):
    rng = random.Random(SEED)
    picked = {}
    for t, n in SAMPLE.items():
        pool = by_type[t]
        ids = sorted(pool)
        local = [i for i in ids if i in region]
        other = [i for i in ids if i not in region]
        k_local = min(len(local), n // 2)
        k_other = min(len(other), n - k_local)
        k_local = min(len(local), n - k_other)
        picked[t] = sorted(rng.sample(local, k_local) + rng.sample(other, k_other), key=lambda q: int(q[1:]))
    return picked


def aksharantar_pairs(zip_path):
    pairs = {}
    with zipfile.ZipFile(zip_path) as z:
        for split in ("train", "valid"):
            with z.open(f"ben_{split}.json") as f:
                for line in io.TextIOWrapper(f, encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["source"] != "Wikidata":
                        continue
                    bn, lat = clean(r["native word"]), clean(r["english word"])
                    letters_bn = sum(1 for c in bn if unicodedata.category(c) == "Lo")
                    if is_bengali_name(bn) and is_latin_name(lat) and letters_bn >= 2 and len(lat) >= 2:
                        pairs.setdefault((bn, lat), f"{split}:{r['unique_identifier']}")
    keys = sorted(pairs)
    picked = random.Random(SEED).sample(keys, min(AK_SAMPLE, len(keys)))
    return [(pairs[k], k[0], k[1]) for k in sorted(picked)], len(keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True, type=Path, help="Wikidata answers of the sampling queries")
    ap.add_argument("--screen-cache", required=True, type=Path, help="Wikidata P31 and description answers of the checks")
    ap.add_argument("--review-cache", required=True, type=Path,
                    help="P1196/P1399/P157, structure-closure and wbgetentities answers of the 2 Dec reviews")
    ap.add_argument("--aksharantar-zip", required=True, type=Path)
    ap.add_argument("--bn-parts", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dropped", required=True, type=Path, help="log of the dropped pairs: qid,type,reason (no name text)")
    ap.add_argument("--summary", required=True, type=Path)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    a.screen_cache.mkdir(parents=True, exist_ok=True)
    a.review_cache.mkdir(parents=True, exist_ok=True)

    by_type, region, shas, drops, events = wikidata_entities(a.cache)
    picked = sample_entities(by_type, region)
    ak, ak_pool = aksharantar_pairs(a.aksharantar_zip)

    bn_names = sorted({by_type[t][q][0] for t in picked for q in picked[t]} | {p[1] for p in ak})
    counts = count_in_parts(bn_names, a.bn_parts)
    wd, screen_shas = wikidata_screen(a.screen_cache, [q for t in picked for q in picked[t]])
    review_shas = wikidata_review(a.review_cache, picked["person"], picked["place"], wd)

    pairs = []          # one dict per pair, the two rows of it under "rows"
    for t in ("person", "place", "org"):
        for qid in picked[t]:
            bn, en, sl = by_type[t][qid]
            reg = "in_bd" if qid in region else "other"
            ty = "event" if t == "place" and qid in events else t       # retag after the sampling: no name changes
            spell = str(latin_is_spelling(bn, en)).lower()
            pairs.append({"id": qid, "type": ty, "bn": bn, "latin": en, "spell": spell, "rows": [
                [bn, "bn", "Beng", ty, "wikidata", "CC0-1.0", qid, sl, reg, counts[bn], spell],
                [en, "en", "Latn", ty, "wikidata", "CC0-1.0", qid, sl, reg, "", spell]]})
    for uid, bn, lat in ak:
        pairs.append({"id": uid, "type": "name_word", "bn": bn, "latin": lat, "spell": "true", "rows": [
            [bn, "bn", "Beng", "name_word", "aksharantar:Wikidata", AK_LICENCE, uid, "", "", counts[bn], "true"],
            [lat, "bn", "Latn", "name_word", "aksharantar:Wikidata", AK_LICENCE, uid, "", "", "", "true"]]})

    # the checks: a pair that fails any of them is dropped (both rows); nothing is drawn to replace it
    dup = {}                                            # the first pair with a spelling keeps it, a later one is a duplicate
    for p in pairs:
        dup.setdefault((p["bn"], p["latin"]), p["id"])
    for p in pairs:
        p["failed"] = checks.pair_failures(p, wd, dup)
    check_counts = {c: dict(sorted(collections.Counter(p["type"] for p in pairs if c in p["failed"]).items()))
                    for c in checks.CHECKS}
    place_kinds = collections.Counter(checks.place_failure_kind(wd[p["id"]]["classes"], checks.place_qids(wd[p["id"]]))
                                      for p in pairs if "not_a_place" in p["failed"])
    hygiene_kinds = collections.Counter()
    for p in pairs:
        if "hygiene" in p["failed"]:
            hygiene_kinds.update(set(checks.hygiene_errors(p["bn"], True)) | set("latin " + e for e in checks.hygiene_errors(p["latin"], False)))
    # TSAI's review of 2 Dec: which of the ids he named do the rules catch on their own, and which only the fallback list
    tsai_rule = sorted((p["id"] for p in pairs if p["id"] in (checks.TSAI_REVIEW_2DEC_PERSONS | checks.TSAI_REVIEW_2DEC_PLACES)
                        and not {"tsai_review_2dec"} & set(p["failed"])), key=lambda q: int(q[1:]))
    tsai_list = sorted((p["id"] for p in pairs if "tsai_review_2dec" in p["failed"]), key=lambda q: int(q[1:]))

    # the labels of the kept Wikidata items from wbgetentities: they keep U+200C and U+200D, which the SPARQL endpoints drop
    kept = [p for p in pairs if not p["failed"]]
    labels, label_shas = wikidata_labels(a.review_cache, [p["id"] for p in kept if p["type"] != "name_word"])
    label_kinds = {"bn": collections.Counter(), "en": collections.Counter()}
    joiner_ids, other_diff = [], []
    for p in kept:
        if p["type"] == "name_word":
            continue
        lab = labels.get(p["id"], {})
        for k, lang in ((0, "bn"), (1, "en")):
            new, kind = restore_joiners(p["rows"][k][0], lab.get(lang))
            label_kinds[lang][kind] += 1
            if kind == "joiner":
                p["rows"][k][0] = new
                p["bn" if lang == "bn" else "latin"] = new
                joiner_ids.append((p["id"], lang))
            elif kind == "other":
                other_diff.append((p["id"], lang))
    changed = sorted({q for q, _ in joiner_ids}, key=lambda q: int(q[1:]))
    new_bn = sorted({p["bn"] for p in kept if p["id"] in changed})
    new_counts = count_in_parts(new_bn, a.bn_parts) if new_bn else {}
    after_joiner = collections.Counter()
    for p in kept:                                       # a changed row is checked again: the label is the one that is kept
        if p["id"] in changed:
            p["rows"][0][9] = new_counts[p["bn"]]
            dup.setdefault((p["bn"], p["latin"]), p["id"])
            p["failed"] = checks.pair_failures(p, wd, dup)
            after_joiner.update(p["failed"])
    kept = [p for p in pairs if not p["failed"]]
    dropped = [p for p in pairs if p["failed"]]
    rows = [r for p in kept for r in p["rows"]]

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["name", "lang", "script", "type", "source", "licence", "id", "sitelinks", "region", "count_bn_sample",
                "latin_is_spelling"])
    w.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    a.out.write_bytes(data)
    buf = io.StringIO()                                 # the drop log: the id, the type and the failed checks; no name text
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["qid", "type", "reason"])
    w.writerows([[p["id"], p["type"], "+".join(p["failed"])] for p in dropped])
    a.dropped.write_bytes(buf.getvalue().encode("utf-8"))

    def file_sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    beng = [r for r in rows if r[2] == "Beng"]
    summary = {
        "rows": len(rows), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "pool_entities": {t: len(v) for t, v in by_type.items()},
        "wikidata_dropped_by_filters": drops,
        "pool_in_bd": {t: sum(1 for q in v if q in region) for t, v in by_type.items()},
        "picked_entities": {t: len(v) for t, v in picked.items()},
        "picked_in_bd": {t: sum(1 for q in v if q in region) for t, v in picked.items()},
        "aksharantar_pairs": {"pool": ak_pool, "picked": len(ak)},
        "bengali_forms_seen_in_sample": sum(1 for r in beng if r[9] > 0),
        "bengali_forms_unseen_in_sample": sum(1 for r in beng if r[9] == 0),
        "pairs_before_checks": dict(sorted(collections.Counter(p["type"] for p in pairs).items())),
        "pairs_kept": dict(sorted(collections.Counter(p["type"] for p in kept).items())),
        "pairs_dropped": dict(sorted(collections.Counter(p["type"] for p in dropped).items())),
        "failed_checks_pairs_by_type": check_counts,
        "not_a_place_by_kind_pairs": dict(sorted(place_kinds.items())),
        "hygiene_kinds_pairs": dict(sorted(hygiene_kinds.items())),
        "latin_is_spelling_false_pairs_before_checks": dict(sorted(collections.Counter(
            p["type"] for p in pairs if p["spell"] == "false").items())),
        "tsai_review_2dec": {"caught_by_rules": tsai_rule, "only_by_fallback_list": tsai_list},
        "joiner_labels": {"bn": {k: label_kinds["bn"].get(k, 0) for k in ("joiner", "missing", "other", "same")},
                          "en": {k: label_kinds["en"].get(k, 0) for k in ("joiner", "missing", "other", "same")},
                          "missing_ids": sorted((p["id"] for p in kept if p["type"] != "name_word" and p["id"] not in labels), key=lambda q: int(q[1:])),
                          "changed_ids": changed, "changed_rows": sorted(joiner_ids, key=lambda t: (int(t[0][1:]), t[1])),
                          "other_difference_ids": sorted(other_diff, key=lambda t: (int(t[0][1:]), t[1])),
                          "failed_after_restore": dict(sorted(after_joiner.items()))},
        "dropped_log": {"file": a.dropped.name, "rows": len(dropped), "sha256": hashlib.sha256(a.dropped.read_bytes()).hexdigest()},
        "seed": SEED,
        "inputs": {"aksharantar_zip_sha256": file_sha(a.aksharantar_zip), "aksharantar_rev": AKSHARANTAR_REV,
                   "bn_parts_sha256": {p.parent.name: file_sha(p) for p in a.bn_parts},
                   "wikidata_query_sha256": shas, "wikidata_screen_query_sha256": screen_shas,
                   "wikidata_review_query_sha256": review_shas, "wikidata_labels_sha256": label_shas},
    }
    a.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs"}, ensure_ascii=False))   # inputs: in the json


if __name__ == "__main__":
    main()
