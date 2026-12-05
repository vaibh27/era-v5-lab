#!/usr/bin/env python3
"""ke2_names_bn_checks.py - the checks that drop a pair from ke2_names_bn_v1.csv (KE2 R4, Bengali).

Credit: the checks are ported from Rajiv Seelam's `ke2_validate.py` of PR #1013 (the hi/sa/mr names list, TSAI-approved),
read at its head 81570b64 (30 Nov 2026), and from his review of this file (PR #969, comment of 30 Nov, validator run at
f60fdc9). Ported from #1013 with the same thresholds and word lists, adapted from Devanagari to Bengali:
  - hygiene (hygiene_errors): the character classes of `hygiene_errors`, Bengali block instead of Devanagari;
  - word alignment (aligned): `aligned`, `tsim`, `dskel`, `lskel` with TH = 0.66 and MERGE_TH = 0.9; the Devanagari
    skeleton table is replaced by a Bengali one (BN below). #1013 has no Bengali-to-Latin map; this one is new, with the
    spelling variants of English sounds (_REWRITES), "of", "the", initialisms and regnal numerals added for Bengali;
  - length ratio 0.6 to 2.6, glued capital initials exempt;
  - person " of " text and regnal numbers (ROM, ORD with the Bengali ordinal words, latin_nums, regnal_ok);
  - place gate: `place_ok` of #1013 (a P31 class must match `PLACE_RE`, none may match `NOT_PLACE_RE`), its
    `STRUCTURE_CLASSES` (road, street, museum, building, dam, station, ... ) and `NOT_PLACE_RE`, read against the Wikidata
    P31 class labels; PLACE_EXTRA_RE adds the units of Bangladesh and South Asia and historical states, and an item with
    no P31 is read from its English description (see place_ok);
  - crime and victim screens: the people classes of #1013 (terrorist, gangster, convicted, assassin, rapist,
    serial killer, mafia, crime victim) read from the English Wikidata description, with jihadist, militant, insurgent,
    killed by a bomb, murdered, executed for, pirates and terror suspects added; the crime-event words of CRIME_EVENT_RE (not
    CRIME_LAT) read against the P31 class labels of an event; a militant, terrorist, insurgent or armed group read from the
    description of an org (crime_org); and #1013's crime label words (CRIME_DEVA, CRIME_LAT) on every row (crime_words);
  - duplicates: the first pair with a spelling is kept, a later one is dropped.
Differences from #1013 are listed in ke2_names_bn_v1.md ("Checks that drop a pair" and its "Comparison with Rajiv's numbers").

Every function here is offline and deterministic; the Wikidata P31 classes and descriptions come in as arguments.
Standard library only.
"""
import collections
import re
import unicodedata as ud
from difflib import SequenceMatcher
from functools import lru_cache

# ---------- names of the checks, in the order in which a pair's reasons are listed ----------
CHECKS = ["translated_word", "not_word_aligned", "hygiene", "length_ratio", "person_of_text", "regnal_number",
          "duplicate", "not_a_place", "crime_event", "crime_person", "crime_person_wd", "crime_org", "crime_words", "tsai_review_2dec"]

ZW = "\u200c\u200d"
# ---------- text hygiene (#1013 hygiene_errors) ----------
BENGALI_OK = re.compile("^[ঀ-৿" + ZW + r" .\-]+$")      # letters, marks, space, dot, hyphen; ZWJ/ZWNJ kept
LATIN_OK = re.compile("^[A-Za-zÀ-ɏ\u02bb-\u02bf\u1e00-\u1eff .'\\-]+$")   # #1013's class + the modifier letters and
#                                       Latin Extended Additional (ḥ, ṣ) that ke2_names_bn.py accepts in a Latin label


def hygiene_errors(s, bengali):
    e = []
    if s != s.strip():
        e.append("leading/trailing space")
    if "  " in s:
        e.append("double space")
    if re.search(r"\s", s.replace(" ", "")):
        e.append("tab/newline")
    if ud.normalize("NFC", s) != s:
        e.append("not NFC")
    if ".." in s:
        e.append("double dot")
    if bengali:
        if "।" in s or "॥" in s:
            e.append("danda in name")
        if re.search("(?<![০-৯])০(?![০-৯])", s):
            e.append("zero used as a dot")
        if "," in s:
            e.append("comma")
        if "'" in s or "’" in s:
            e.append("apostrophe")
        if not BENGALI_OK.match(s):
            e.append("non-Bengali character")
        if re.search(r"[A-Za-z]", s):
            e.append("Latin letter in Bengali")
        if re.search(r"\s\.", s):
            e.append("space before a dot")
    else:
        if "," in s:
            e.append("comma")
        if "&" in s:
            e.append("ampersand")
        if re.search("[\u2010-\u2015\u2212]", s):
            e.append("dash")
        if not LATIN_OK.match(s):
            e.append("non-Latin character")
    return e
# #1013 also flags a Latin "no space after a dot" (M.A. Jalil, F.C.); it is not applied here: those are accepted spellings of
# Wikidata labels, this file drops and never edits, and Rajiv's run on this file did not list it.


# ---------- skeletons: do the Latin and the Bengali spell the same words? ----------
# Bengali letter -> a common consonant skeleton (the Latin side is reduced to the same letters by lskel). Vowel letters and
# vowel signs are dropped, so are h and y and the halant. Aspirates fold into their plain letter (kh k, gh g, ch c ...),
# the three sibilants into s, ba/bha into b (Latin v and w also give b), ya (য) into j, but y after a halant (ya-phala)
# and য় into y, which is dropped. ঙ ঞ ণ ন ং ঁ all give n; ড় ঢ় give r (or d, see bskel's rm).
BN = {"ক": "k", "খ": "k", "গ": "g", "ঘ": "g", "ঙ": "n", "চ": "c", "ছ": "c", "জ": "j", "ঝ": "j", "ঞ": "n", "ট": "t", "ঠ": "t",
      "ড": "d", "ঢ": "d", "ণ": "n", "ত": "t", "থ": "t", "দ": "d", "ধ": "d", "ন": "n", "প": "p", "ফ": "p", "ব": "b", "ভ": "b",
      "ম": "m", "য": "j", "র": "r", "ল": "l", "শ": "s", "ষ": "s", "স": "s", "হ": "h", "ৎ": "t", "ং": "n", "ঃ": "h", "ঁ": "n",
      "ৃ": "r", "ঋ": "r", "ৰ": "r", "ৱ": "b"}


@lru_cache(None)
def bskel(s, rm=0):
    """Consonant skeleton of a Bengali string. rm = 0: ড় ঢ় give r and ড ঢ give d; rm = 1: the other way round."""
    r1, r2 = ("r", "d") if rm == 0 else ("d", "r")        # r1: ড় ঢ় (with nukta); r2: ড ঢ (plain)
    s = ud.normalize("NFC", s).replace("জ্ঞ", "G")
    s = ud.normalize("NFD", s)
    for ch in ZW:
        s = s.replace(ch, "")
    s = s.replace("য\u09bc", "y").replace("ড\u09bc", "\x01").replace("ঢ\u09bc", "\x01").replace("\u09bc", "")
    out, prev = [], ""
    for ch in s:
        if ch == "G":
            out.append("G")
        elif ch == "\x01":
            out.append(r1)
        elif ch == "য" and prev == "\u09cd":
            pass                                           # ya-phala: a glide, not a j
        elif ch in ("ড", "ঢ"):
            out.append(r2)
        elif ch in BN:
            out.append(BN[ch])
        prev = ch
    t = re.sub(r"[hy]", "", "".join(out))
    return re.sub(r"(.)\1+", r"\1", t)


# Spelling variants of a Latin word that the Bengali form may write differently. Each is a rewrite of the lower-case letters,
# tried alone and together (lskel_variants). #1013's modes are: dny/gy/jn as G (bit 1), g before e or i as j (bit 2; ours also
# before y), m before a consonant as n (bit 4), v or w between vowels dropped (bit 8) and b as v (here the fold maps v and w to b
# for every word instead). Added for Bengali: an initial w dropped (16) and ng as n (32), and the rest:
#   64  s said as z, written জ (House হাউজ, News নিউজ, Lisa লিজা)        128 w as a vowel after a, e, o (Dowd দাউদ)
#   256 th written স (Harith হারিস, Arabic names)                         512 Italian c before e or i written চ (Lucio লুচিও, ricci রিচি)
#   1024 ch as k (Technology টেকনোলজি)   2048 silent gh (Hugh হিউ)   4096 wh as h (Who হু)
#   8192 -tio/-tia as শি (Horatio হোরাশিও)   65536 v as f (van ফন)   131072 initial x as z (Xoom জুম)
_REWRITES = [
    (1, lambda s: re.sub(r"dny|gy|jn", "G", s)),                    # জ্ঞ
    (2, lambda s: re.sub(r"g(?=[eiy])", "j", s)),                   # George, -logy
    (4, lambda s: re.sub(r"m(?=[^aeiou])", "n", s)),                # anusvara written m
    (8, lambda s: re.sub(r"(?<=[aeiou])[vw](?=[aeiou])", "", s)),   # v or w between vowels dropped
    (16, lambda s: re.sub(r"^w", "", s)),                           # ours: word-initial w dropped (Washington)
    (32, lambda s: s.replace("ng", "n")),                           # ours
    (64, lambda s: s.replace("s", "j")),
    (128, lambda s: re.sub(r"(?<=[aeo])w", "", s)),
    (256, lambda s: s.replace("th", "s")),
    (512, lambda s: re.sub(r"c+(?=[ei])", "C", s)),
    (1024, lambda s: s.replace("ch", "k")),                          # ch as k (Technology, Michael)
    (2048, lambda s: s.replace("gh", "")),                           # a silent gh (Hugh, Hughes)
    (4096, lambda s: s.replace("wh", "h")),                          # wh as h (Who)
    (8192, lambda s: re.sub(r"ti(?=[oa])", "s", s)),                 # -tio, -tia as শি (Horatio হোরাশিও)
    (65536, lambda s: s.replace("v", "f")),                          # Dutch and German v said f (van ফন)
    (131072, lambda s: re.sub(r"^x", "z", s)),                       # a word-initial x said z (Xoom জুম)
]


def _letters(s):
    s = ud.normalize("NFKD", s.lower())
    return "".join(c for c in s if c.isalpha())


def _fold(s):
    for a, b in [("chh", "C"), ("sh", "s"), ("ch", "C"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("ph", "p"), ("gh", "g"),
                 ("jh", "j"), ("kh", "k"), ("ck", "k"), ("w", "b"), ("v", "b"), ("z", "j"), ("q", "k"), ("f", "p"),
                 ("x", "ks")]:
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = s.replace("c", "k").replace("C", "c")
    s = re.sub(r"[aeiou]", "", s)
    s = re.sub(r"[hy]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


@lru_cache(None)
def lskel(s, mode=0):
    """Consonant skeleton of a Latin string (the same letters as bskel). mode: the sum of the bits of _REWRITES to apply
    (1 dny/gy/jn as G, 2 g before e or i as j, 4 m before a consonant as n, 8 v or w between vowels dropped, 16 a word-initial
    w dropped, 32 ng as n, 64 s as j, 128 w after a, e or o dropped, 256 th as s, 512 c before e or i as ch, 1024 ch as k, 2048 gh dropped, 4096 wh as h, 8192 ti before o or a as s, 65536 v as f, 131072 initial x as z)."""
    s = _letters(s)
    for bit, rw in _REWRITES:
        if mode & bit:
            s = rw(s)
    return _fold(s)


@lru_cache(None)
def lskel_variants(s):
    """The set of skeletons of a Latin word under every combination of the rewrites (those that change nothing add nothing)."""
    cur = {_letters(s)}
    for _, rw in _REWRITES:
        cur |= {rw(x) for x in cur}
    return frozenset(_fold(x) for x in cur)


@lru_cache(None)
def bskel_variants(s):
    return frozenset({bskel(s, 0), bskel(s, 1)})


# Bengali spellings of the English letter names, for an initial in the Latin form (J. D. Bernal) and for an all-capitals
# token (HSBC = এইচএসবিসি, GPH = জিপিএইচ), which is matched letter by letter against the Bengali words written together
LET = {"a": ["এ", "এই"], "b": ["বি"], "c": ["সি"], "d": ["ডি"], "e": ["ই"], "f": ["এফ"], "g": ["জি"], "h": ["এইচ", "এচ"],
       "i": ["আই"], "j": ["জে"], "k": ["কে"], "l": ["এল"], "m": ["এম"], "n": ["এন"], "o": ["ও"], "p": ["পি"],
       "q": ["কিউ"], "r": ["আর"], "s": ["এস"], "t": ["টি"], "u": ["ইউ"], "v": ["ভি"],
       "w": ["ডব্লিউ", "ডাব্লিউ", "ডব্লু", "ডাবলিউ", "ডাব্লু"], "x": ["এক্স"], "y": ["ওয়াই"], "z": ["জেড"]}
THE_BN = ("দ্য", "দি", "দা", "দ")             # the Latin word "the" (The Who দ্য হু, The Indian Express দি ইন্ডিয়ান এক্সপ্রেস)
LET_NAMES = {x for v in LET.values() for x in v}
OF_BN = ("অব", "অফ", "অভ")                  # the Latin word "of" (Port of Spain পোর্ট অব স্পেন, Bank of England)


@lru_cache(None)
def initialism_re(token):
    """A regex that matches the Bengali letter-name spellings of an all-capitals Latin token, written together."""
    return re.compile("".join("(?:" + "|".join(LET[c] ) + ")" for c in token.lower()))


def is_initialism(token):
    return len(token) >= 2 and token.isalpha() and token.isascii() and token.isupper()


@lru_cache(None)
def tsim(d, l):
    """Similarity (0 to 1) of one Bengali word and one Latin word."""
    if len(l) == 1:                                        # a Latin initial must match a Bengali initial
        d = d.rstrip("\u09cd")
        if d in LET.get(l.lower(), []):
            return 1.0
        if len(d) <= 2 and d[0] in "অআইঈউঊঋএঐওঔ" and l.lower() in "aeiouy":      # a Bengali vowel letter for an initial (আ for A)
            return 1.0
        k = bskel(d)
        return 1.0 if len(d) <= 3 and len(k) == 1 and k == lskel(l + "a")[:1] else 0.0
    if l.lower() == "of" and d in OF_BN:
        return 1.0
    if l.lower() == "the" and d in THE_BN:
        return 1.0
    if len(l) >= 4 and d.rstrip("\u09cd") in LET_NAMES:   # a Bengali initial is no match for a whole Latin name (জে / Joseph)
        return 0.0
    best = 0.0
    for b in lskel_variants(l):
        for a in bskel_variants(d):
            if not a and not b:
                return 1.0
            if a and b:
                best = max(best, SequenceMatcher(None, a, b).ratio())
    return best


TH = 0.66          # #1013: one word against one word
MERGE_TH = 0.9     # #1013: one word against 2-3 joined words must match closely (catches a dropped title or word)


def _drop_agreeing_numeral(D, L):
    """A regnal numeral stands before the name in Bengali (দ্বিতীয় চন্দ্রগুপ্ত) and after it in Latin (Chandragupta II): when each
    side has exactly one and the two agree, both are taken out before the words are lined up."""
    bi = [i for i, t in enumerate(D) if t in ORD]
    li = [j for j, t in enumerate(L) if t in ROM and j > 0 and not (t == "I" and j < len(L) - 1 and L[j + 1] not in ("of", "and"))]
    if len(bi) == 1 and len(li) == 1 and ORD[D[bi[0]]] == ROM[L[li[0]]]:
        return D[:bi[0]] + D[bi[0] + 1:], L[:li[0]] + L[li[0] + 1:]
    return D, L


def aligned(bn, latin, th=TH):
    """True if the Bengali and the Latin words line up in order: 1:1 at similarity >= th, or one word against two or three
    joined words at similarity >= MERGE_TH (#1013 `aligned`)."""
    D = [t for t in re.split(r"[\s.\-।]+", ud.normalize("NFC", bn)) if t]
    latin = re.sub(r"(?<=[A-Za-z])-e-", "e ", latin)           # the Persian -e- (Ulema-e-Hind) is written on the word before it
    latin = re.sub(r"(?<![A-Za-z])(?:[A-Z]\.){2,}", lambda m: m.group(0).replace(".", ""), latin)    # H.S.B.C. is the token HSBC
    L = [t for t in re.split(r"[\s.\-]+", latin.replace("'", "").replace("’", "")) if t]
    D, L = _drop_agreeing_numeral(D, L)
    n, m = len(D), len(L)
    if not n or not m:
        return False

    @lru_cache(None)
    def f(i, j):
        if i == n and j == m:
            return True
        for di in (1, 2, 3):
            for dj in (1, 2, 3):
                if (di > 1 and dj > 1) or i + di > n or j + dj > m:
                    continue
                if dj > 1 and any(len(x) == 1 for x in L[j:j + dj]):
                    continue
                if di > 1 and len(L[j]) == 1:
                    continue
                if tsim("".join(D[i:i + di]), "".join(L[j:j + dj])) >= (th if di == dj == 1 else MERGE_TH) \
                        and f(i + di, j + dj):
                    return True
        if j < m and is_initialism(L[j]):                         # HSBC: one Latin token, the Bengali letter names written together
            for di in range(1, min(n - i, len(L[j]) + 1) + 1):
                if initialism_re(L[j]).fullmatch("".join(D[i:i + di])) and f(i + di, j + 1):
                    return True
        return False
    return f(0, 0)


# ---------- length ratio (#1013: 0.6 to 2.6, glued capital initials such as "JRD Tata" exempt) ----------
RATIO_MIN, RATIO_MAX = 0.6, 2.6


def ratio(bn, latin):
    return len(latin.replace(" ", "")) / max(len(bn.replace(" ", "")), 1)


def ratio_ok(bn, latin):
    return RATIO_MIN <= ratio(bn, latin) <= RATIO_MAX or bool(re.search(r"\b[A-Z]{2,4}\b", latin))


# ---------- person " of " text and regnal numbers ----------
ROM = {r: i for i, r in enumerate("I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX".split(), 1)}
ORD = {"প্রথম": 1, "দ্বিতীয়": 2, "তৃতীয়": 3, "চতুর্থ": 4, "পঞ্চম": 5, "ষষ্ঠ": 6, "সপ্তম": 7, "অষ্টম": 8, "নবম": 9, "দশম": 10,
       "একাদশ": 11, "দ্বাদশ": 12, "ত্রয়োদশ": 13, "চতুর্দশ": 14, "পঞ্চদশ": 15, "ষোড়শ": 16, "সপ্তদশ": 17, "অষ্টাদশ": 18,
       "ঊনবিংশ": 19, "উনবিংশ": 19, "বিংশ": 20}
DIG = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def bn_nums(s, latin=""):
    lk = {lskel(t) for t in latin.split()}
    out = []
    for t in re.split(r"[\s,\-]+", s):
        t2 = t.translate(DIG)
        if re.fullmatch(r"\d+", t2):
            out.append(int(t2))
            continue
        for w, v in ORD.items():
            if t == w and bskel(w) not in lk:              # an ordinal word that is also a Latin word of the name is no number
                out.append(v)
                break
    return sorted(out)


def latin_nums(s):
    out = []
    toks = s.replace(",", " ").split()
    for k, t in enumerate(toks):
        if k > 0 and t in ROM and not (t == "I" and k < len(toks) - 1 and toks[k + 1] not in ("of", "and")):
            out.append(ROM[t])
        elif re.fullmatch(r"\d+(st|nd|rd|th)?", t):
            out.append(int(re.match(r"\d+", t).group()))
    return sorted(out)


def regnal_ok(bn, latin):
    return bn_nums(bn, latin) == latin_nums(latin)


def has_of(latin):
    return bool(re.search(r"\bof\b", latin))


# ---------- place class screen: the P31 (instance of) class labels of a place row ----------
# #1013 STRUCTURE_CLASSES, matched on the class label's words (so "road bridge", "elevated station", "office building",
# "art museum", "commercial traffic aerodrome" count), plus the exceptions it had.
STRUCTURE_CLASSES = {"road", "street", "museum", "building", "residential building", "built structure", "barrage", "dam", "mausoleum",
                     "railway station", "metro station", "station located on surface", "airport", "amusement park",
                     "astronomical observatory", "venue", "official residence", "tower", "monument", "Mughal gardens", "palace",
                     "stepwell"}
# Religious buildings are structures (TSAI's review of 30 Nov 2026 on #969, which overrides the parity with #1013, whose PLACE_RE
# keeps them): mosque, masjid, temple (also "temple complex"), mandir, church, chapel, cathedral, basilica, shrine, tomb, mausoleum,
# dargah, gurdwara, synagogue, pagoda, monastery, matha, stupa and vihara.
_STRUCTURE_WORDS = (r"road|street|museum|buildings?|dam|barrage|mausoleum|station|airport|aerodrome|amusement park|"
                    r"observatory|venue|residence|tower|monument|palace|stepwell|skyscraper|built structure|"
                    r"stadium|arena|pitch|cricket (field|ground)|sports complex|"
                    r"Mughal gardens|gateways?|gates?|city walls?|walls?|forts?|fortress(es)?|fortifications?|castles?|minarets?|"
                    r"market crosses|market cross|buttercross|cathedrals?|"
                    r"highways?|abbeys?|concentration camps?|separation barriers?|cordons?")
_RELIGIOUS_WORDS = (r"mosques?|masjids?|temples?|temple complex(es)?|mandirs?|churche?s?|chapels?|basilicas?|shrines?|tombs?|"
                    r"mausoleums?|dargahs?|gurdwaras?|synagogues?|pagodas?|monaster(y|ies)|mathas?|stupas?|viharas?")
# The class QIDs of the structure classes of #972 (the English R4, teams/01-data-a/ke2/names_en.py, NOT_PLACE), matched on the
# P31 class QIDs of the cache (direct P31 only: #972 uses P31/P279*, which this cache does not hold, so a subclass is caught by its
# label words above instead): building, road, highway, dam, museum, railway station, station, airport, religious building, mosque,
# abbey, monument, tower, castle, castle ruin, fortification, fortress, fort, city gate, wall, separation barrier, cordon,
# concentration camp, destroyed building or structure; built structure (Q811979), which #972 names in its text and in its NOT_ORG
# but not in its NOT_PLACE tuple; and, from its NOT_PLACE, a human, a ministry, a titular see, a military base
# and an ecclesiastical district (dioceses and eparchies).
STRUCTURE_QIDS = frozenset("Q41176 Q34442 Q269949 Q12323 Q33506 Q55488 Q12819564 Q1248784 Q24398318 Q32815 Q160742 Q4989906 Q12518 "
                           "Q23413 Q17715832 Q57821 Q57831 Q1785071 Q82117 Q42948 Q27627826 Q1784293 Q152081 Q19860854 Q811979".split())
# A settlement or an administrative place class (a direct P31): city, town, village, municipality, human settlement, big city.
# An item with one of them is exempt from the monument branch of the closure (a tell, a mound, reaches monument: Jericho is a
# city). It is not exempt from building or military base: thanas and cantonment towns are buildings (TSAI, 2 Dec) and have no class
# of this list. Only the closure answer Q4989906 is exempted, never a direct P31.
SETTLEMENT_QIDS = frozenset("Q515 Q3957 Q532 Q15284 Q486972 Q1549591 Q200250".split())
MONUMENT_QID = "Q4989906"
NOT_PLACE_QIDS = STRUCTURE_QIDS | frozenset("Q5 Q192350 Q15217609 Q245016 Q1492823".split())
STRUCTURE_BASE_RE = re.compile(r"\b(" + _STRUCTURE_WORDS + r")\b", re.I)
RELIGIOUS_RE = re.compile(r"\b(" + _RELIGIOUS_WORDS + r")\b", re.I)
STRUCTURE_RE = re.compile(r"\b(" + _STRUCTURE_WORDS + "|" + _RELIGIOUS_WORDS + r")\b", re.I)
# #1013 NOT_PLACE_RE, as is
NOT_PLACE_RE = re.compile(
    r'architect|style|culture|history|geography|cuisine|\bart\b|music|dance|literature|university|college|school|institut|academ|diocese|archdiocese|statue|sculpture|battle|war\b|siege|murder|massacre|killing|accident|derailment|post office|court|council|society|organi[sz]ation|association|company|business|enterprise|publish|festival|holiday|award|fire\b|election|language|dialect|cattle|breed|power station|refinery|factory|project|scheme|program|party|newspaper|periodical|magazine|film|book|religion|buddhism|jainism|hinduism|deity|team|club|ethnic|caste|tribe|dynasty|event|disaster|proposed|time zone|calendar|board\b|agency|research|library|hospital|bank|broadcast|radio|rapid transit|monorail|railway line|aerial lift|restaurant|shopping|market|congress|convention|protest|ritual|prayer|celebration|population|singer|instrument|cultivar|tree\b|farming|list article|movement|proposition|ministry|committee|governing body|service',
    re.I)
# #1013 PLACE_RE as is: the class labels that make an item a place (the positive gate)
PLACE_RE = re.compile(
    r'settlement|village|town|city|metropol|constituency|neighbo|suburb|vorort|subdivision|region|territor|\barea\b|mountain|hill|river|stream|watercourse|creek|lake|lagoon|marsh|solonchak|plain|waterfall|glacier|pass\b|valley|cave|cape|desert|wetland|island|gulf|bay|beach|forest|park|refuge|protected|fort|palace|residence|estate|temple|mosque|gurdwara|church|monastery|matha|ashram|stupa|minaret|tower|tomb|mausoleum|dolmen|stepwell|ghat|archaeological|heritage|historic site|religious site|museum|zoo|garden|venue|building|structure|landmark|monument|column|arch\b|road|street|tunnel|station|airport|lighthouse|dam|barrage|reservoir|state of india|sovereign state|union territory|princely state|historical country|municipal|panchayat|cantonment|hamlet|locality|slum|residential|pilgrimage|sacred place|observatory|amusement park|ancient city|geographical|physical location|administrative|census town',
    re.I)
# added for the Bengali data: administrative units of Bangladesh and South Asia that #1013's list (India) lacks, other
# countries' units, and states and countries of any age. Structures stay out: they are not here, and STRUCTURE_RE drops them.
PLACE_EXTRA_RE = re.compile(
    r'union council|upazila|upazilla|union of bangladesh|\bunion\b|thana|\bward\b|mouza|mauza|mahalla|mahalle|\bpara\b|'
    r'district|division|county|commune|comune|prefecture|province|oblast|governorate|canton|borough|parish|township|'
    r'municipality|\bcapital\b|polis|\bstate\b|\bcountry\b(?! (house|inn|pub|store|code|seat))|\bnation\b|republic|kingdom|empire|colony|presidency|'
    r'personal union|ancient civili[sz]ation|enclave|microstate|autonomous|first-level|second-level|urban area|'
    r'\bquarter\b|\bcity\b|rural|populated place|tourist destination|world heritage|spring|canyon|fjord|\bsound\b|'
    r'volcano|cinder cone|fissure|\bmons\b|patera|\btell\b|\bsummit\b|basin|graben|shoal|haor|\bbil\b|\bbeel\b|notified area|'
    r'planned community|mining region|former settlement|submerged settlement|settlement site|historical region|'
    r'geographical feature|body of water|urban garden|botanical garden|safari park|hot spring|'
    r'pond|forest beat|Growth centre|bantustan|uzlah|tourist attraction|tourist spot|paleontological site|'
    r'\bsea\b|plateau|trench|islet|\bstrait\b|archipelago|peninsula|\breef\b|\batoll\b', re.I)
# PLACE_EXTRA_RE holds geographic features (seas, plateaus, trenches, islets, ...), administrative units, states and countries,
# and a few place-like classes (tourist attraction, tourist destination, botanical and urban gardens, safari park). "country", "nation"
# and "quarter" are whole class words, so "country house", "religious denomination" and "headquarters" are not places. Structures (gate, city wall, fort, castle,
# minaret, tower, cathedral, market cross, kasbah, dzong, ...) are not here: STRUCTURE_RE drops them. Religious buildings (mosque,
# temple, church, shrine, tomb, ...) are structures too, following TSAI's review of 30 Nov 2026 on #969; this differs from #1013,
# whose PLACE_RE keeps mosques, temples, churches, tombs and monasteries and whose STRUCTURE_CLASSES do not list them.
# added for the Bengali data (Rajiv's list of non-place rows): brothel, power plant, madrasa, international body, trade union
NOT_PLACE_EXTRA = re.compile(r"brothel|power plant|nuclear|madrasa|madrassa|seminary|kindergarten|intergovernmental|"
                             r"\binternational\b.*\b(body|treaty)\b|trade union|labou?r union|student union|ecclesiastical district|eparch\w*|titular see|military base|naval base|air base|"
                             r"\bfestival\b|\bfair\b|carnival|recurring (\w+ )?event|annual event|\borgani[sz]ation\b|non-?profit|\bsociety\b", re.I)
# class labels that hold a word of the lists but are places: a college town, a union council of Bangladesh, a market town
PLACE_LABEL_OK = re.compile(r"college town|university town|union council|market town|municipal council|city council|"
                            r"school district|sacred place|marketplace town|cultural region", re.I)


def class_is_hard_not_place(label):
    """A structure class (#1013 STRUCTURE_CLASSES) or an extra class: one such class on an item is enough to drop the item."""
    return not PLACE_LABEL_OK.search(label) and bool(STRUCTURE_RE.search(label) or NOT_PLACE_EXTRA.search(label))


def class_is_not_place(label):
    """True when one P31 label says the item is not a place (#1013 lists, see above)."""
    if PLACE_LABEL_OK.search(label):
        return False
    return bool(NOT_PLACE_RE.search(label) or class_is_hard_not_place(label))


def class_is_place(label):
    """#1013's positive gate on one class: a PLACE_RE word (or one of the added units) and no NOT_PLACE_RE word."""
    if PLACE_LABEL_OK.search(label):
        return True
    return bool(PLACE_RE.search(label) or PLACE_EXTRA_RE.search(label)) and not class_is_not_place(label)


# no P31: the English description must name a place class (and no structure or not-place class)
DESC_PLACE_RE = re.compile(
    r"settlement|village|\btown\b|\bcity\b|\bunion\b|upazila|upazilla|thana|\bward\b|mouza|\bpara\b|locality|neighbou?rhood|"
    r"suburb|\blake\b|\bpond\b|\briver\b|stream|\bcanal\b|waterfall|\bcave\b|forest|\bisland\b|mountain|\bhill\b|"
    r"archaeological site|\bpark\b|district|municipality|\bregion\b|\barea\b|beach|\bbay\b|valley|\bhaor\b|\bbeel\b|"
    r"wetland|\bplain\b|\bcape\b|\bdesert\b|\bdivision\b|\bprovince\b|\bcountry\b|\bstate\b|\bcounty\b|\bcommune\b|"
    r"\bmahalla\b|\bvillages?\b|historical site|pilgrimage|heritage site", re.I)


def desc_is_place(desc):
    """The fallback for an item with no P31 class: the English description names a place class and nothing else."""
    d = desc or ""
    if not d or STRUCTURE_RE.search(d) or NOT_PLACE_EXTRA.search(d):
        return False
    first = re.split(r"\b(?:in|of|at|near|on|under|from)\b", d, maxsplit=1)[0]      # the class is the part before "in ..."
    return bool(DESC_PLACE_RE.search(first)) and not NOT_PLACE_RE.search(first)


# a description that begins with an event or an organisation (up to its first "in", "of", ...) is no place: a festival held at a temple,
# a temple society
EVENT_ORG_DESC_RE = re.compile(r"^\W*(\w+ ){0,2}(festival|fair|carnival|mela|pooram|jatra|society|organi[sz]ation|association|club)\b", re.I)


def desc_is_event_or_org(desc):
    d = desc or ""
    first = re.split(r"\b(?:in|of|at|near|on|under|from)\b", d, maxsplit=1)[0]
    return bool(EVENT_ORG_DESC_RE.search(first))


def place_ok(classes, desc="", qids=()):
    """#1013's gate, kept: a place item needs at least one P31 class that is a place class (PLACE_RE or an added unit, and
    no NOT_PLACE_RE word), and none of its classes may be a structure or extra class (road, street, dam, museum, building,
    station, airport, tower, monument, palace, mausoleum, venue, power plant, brothel, ...). A class that is in no list (a
    lander, a trademark, a tram stop, a stadium) is no place class. An item with 'mosque' and 'educational institution' stays
    a place; one with only 'college' does not. An item with no P31 passes only if its English description names a place."""
    labels = list(classes)
    if not labels:
        return desc_is_place(desc)  # (an item with no P31 has no class QID either)
    if desc_is_event_or_org(desc) or any(class_is_hard_not_place(c) for c in labels) or NOT_PLACE_QIDS & set(qids or ()):
        return False
    return any(class_is_place(c) for c in labels)


PLACE_KINDS = [("event_or_organisation", re.compile(r"festival|\bfair\b|carnival|recurring|annual event", re.I)),
               ("structure", STRUCTURE_BASE_RE),
               ("religious_building", RELIGIOUS_RE),
               ("education", re.compile(r"universit|college|school|institut|academ|madrasa|madrassa|seminary|educational|library", re.I)),
               ("language", re.compile(r"language|dialect", re.I)),
               ("geography_of", re.compile(r"geography", re.I)),
               ("rapid_transit", re.compile(r"rapid transit|monorail|railway line|aerial lift", re.I)),
               ("restaurant_shopping_brothel", re.compile(r"restaurant|shopping|brothel|market|club|hotel", re.I)),
               ("power_plant", re.compile(r"power plant|power station|nuclear|refinery|factory", re.I)),
               ("organisation_or_other", re.compile(r".", re.S))]


def place_failure_kind(classes, qids=()):
    """Why place_ok is False: 'no_p31', or the first of PLACE_KINDS that holds a class of the item; an item that only a class QID or a
    subclass reached through P279* drops (a thana reaches building) is 'structure_via_subclass'."""
    if not classes:
        return "no_p31"
    for kind, rx in PLACE_KINDS[:-1]:
        if any(rx.search(c) for c in classes):
            return kind
    if NOT_PLACE_QIDS & set(qids or ()):
        return "structure_via_subclass"
    return PLACE_KINDS[-1][0]


# ---------- crime and victim screen ----------
# Events: P31 class labels that name a crime. Decision 4 words (killing, massacre, assassination, attack, bombing,
# hijacking, terrorist incident, mass shooting) and #1013's CRIME_LAT words (murder, rape, massacre, lynching, kidnapping,
# riots); "suicide" alone is no crime.
CRIME_EVENT_RE = re.compile(r"massacre|murder|killings?\b|assassination|\battacks?\b|bombing|hijack|terroris|shooting|"
                            r"\brape\b|war crime|lynching|kidnapping|abduction|riots?\b|(?<!sui)cide\b|crime", re.I)
# People: the English Wikidata description (#1013: terrorist, gangster, convicted of ..., assassin, rapist, serial killer,
# mafia, victim of a crime; politicians and others merely accused are kept).
CRIME_PERSON_RE = re.compile(
    r"\b(terrorists?|jihadists?|militants?|insurgents?|hijackers?|gangsters?|mobsters?|mafia|serial killers?|murderers?|"
    r"terror(ism)? suspects?|suspected terrorists?|rapists?|assassins?|assassinated|murdered|war criminals?|convicted|hit ?men|"
    r"executed for|tried and executed|"
    r"killed (by|in) (an? |the )?(\w+ ){0,2}(bomb|bombing|attack|shooting|explosion|blast|massacre|ambush|riot)|"
    r"(murder|crime|homicide|rape|massacre|terror\w*) victims?|victims? of (a |the )?(murder|crime|homicide|rape|massacre|"
    r"terror\w*)|involved in (the )?assassination)\b", re.I)

# #1013's crime words on every row (its CRIME_DEVA and CRIME_LAT): a Bengali name word of a killing, rape, kidnapping or case,
# and the Latin words murder, killing, death of, rape, massacre, case, lynching, victim, kidnapping, assassination of, riot
CRIME_BN = {"হত্যা", "হত্যাকাণ্ড", "হত্যাকান্ড", "গণহত্যা", "ধর্ষণ", "কাণ্ড", "কান্ড", "মামলা", "অপহরণ", "খুন", "দাঙ্গা"}
CRIME_LAT = re.compile(r"\b(murder\w*|killings?|death of|rape|massacre|case|lynching|victims?|kidnapping|hatyakand|"
                       r"assassination of|riots?)\b", re.I)


# Organisations: the English description names a militant, terrorist, insurgent or armed group (an armed organisation)
CRIME_ORG_RE = re.compile(
    r"\b(militants?|terroris[tm]|insurgents?|jihadists?|guerrilla|separatist)( \w+){0,3} "
    r"(organi[sz]ations?|groups?|movements?|fronts?|networks?|factions?|forces?|outfits?)\b|"
    r"\barmed (groups?|organi[sz]ations?)\b", re.I)
# a description with one of these words is not a crime organisation: counter-terrorism and anti-terrorism forces, support groups of
# victims, police, border guards and armies, and the liberation war of 1971 (freedom fighters, resistance)
CRIME_ORG_SAFE_RE = re.compile(
    r"\b(anti|counter)[- ]?(terror|insurg|separat|militan|guerrilla|jihad)\w*|victims? of|border guard|task force|police|army|armed forces|security forces?|law enforcement|"
    r"liberation war|freedom fighters?|resistance|war of independence|\b1971\b", re.I)


def crime_org(desc):
    d = desc or ""
    return bool(CRIME_ORG_RE.search(d)) and not CRIME_ORG_SAFE_RE.search(d)


def crime_words(bn, latin):
    return bool(CRIME_BN & set(re.split(r"[\s.\-]+", bn))) or bool(CRIME_LAT.search(latin))


def crime_event(classes):
    return any(CRIME_EVENT_RE.search(c) for c in classes)


# a lower-case "pirate" or "pirates" (not the Pirate Party, not a sports team such as the Pirates, which are capitalised)
PIRATE_RE = re.compile(r"\bpirates?\b|^Pirate\b(?! Party)")


# TSAI's review of 2 Dec 2026 on #969 named kept rows that the screens above did not catch. Person rows: a crime screen of the kept
# persons found these Wikidata ids on homicide, murder or capital punishment (P1196 manner of death), convicted (P1399) or killed
# by (P157); place rows: these had the class building. The rules (crime_person_wd for persons, the P279* closure of the structure
# classes for places) catch them on their own; the ids stay here only as a fallback, reason `tsai_review_2dec`, and are used only
# for a row that no rule caught.
TSAI_REVIEW_2DEC_PERSONS = frozenset("Q1112971 Q11903 Q1322445 Q14356 Q18988084 Q19878 Q20824334 Q31725950 Q343327 Q4666114 Q5232144 "
                                     "Q587593 Q6943009 Q86913668 Q299574 Q315214 Q53620 Q57675 Q7631759 "
                                     "Q24334 Q149136 Q189147".split())          # the last three: manner of death suicide (2 Dec, #978)
TSAI_REVIEW_2DEC_PLACES = frozenset("Q18126443 Q4840673 Q60771890 Q66602007 Q6917688 Q958334".split())


def place_qids(info):
    """The direct P31 class QIDs of an item plus the structure classes that it reaches through P31/P279*, except that an item with a
    settlement class (SETTLEMENT_QIDS) does not count the monument it reaches through a subclass (a tell is a mound is a monument)."""
    direct = list(info.get("qids", ()))
    closure = list(info.get("closure", ()))
    if SETTLEMENT_QIDS & set(direct):
        closure = [q for q in closure if q != MONUMENT_QID]
    return direct + closure


def crime_person_wd(signals):
    """A person whose Wikidata statements say homicide, murder, capital punishment or suicide as the manner of death (P1196, or a
    subclass of these; suicide since TSAI's review of 2 Dec, to match the #978 ruling), a conviction (P1399, any) or a killer (P157,
    any). signals: {"homicide": [...], "suicide": [...], "convicted": [...], "killed_by": [...]}."""
    s = signals or {}
    return bool(s.get("homicide") or s.get("suicide") or s.get("convicted") or s.get("killed_by"))


def crime_person(desc):
    d = desc or ""
    return bool(CRIME_PERSON_RE.search(d)) or bool(PIRATE_RE.search(d))


# ---------- all checks on one pair ----------
def pair_failures(p, wd, first_seen):
    """p: dict with type, bn, latin, spell ('true'/'false'), id. wd: Wikidata id -> {'classes': [labels], 'desc': text}
    (empty for an Aksharantar pair). first_seen: (bn, latin) -> id of the first pair that has it (a later pair with the same forms is a duplicate). Returns the failed check names, in CHECKS order."""
    out = []
    bn, la, ty = p["bn"], p["latin"], p["type"]
    info = wd.get(p["id"], {"classes": [], "desc": ""})
    if p["spell"] == "false":
        out.append("translated_word")
    if not aligned(bn, la):
        out.append("not_word_aligned")
    if hygiene_errors(bn, True) or hygiene_errors(la, False):
        out.append("hygiene")
    if not ratio_ok(bn, la):
        out.append("length_ratio")
    if ty == "person" and has_of(la):
        out.append("person_of_text")
    if not regnal_ok(bn, la):
        out.append("regnal_number")
    if first_seen.get((bn, la), p["id"]) != p["id"]:
        out.append("duplicate")
    if ty == "place" and not place_ok(info["classes"], info["desc"], place_qids(info)):
        out.append("not_a_place")
    if ty in ("event", "place") and crime_event(info["classes"]):
        out.append("crime_event")
    if ty == "person" and crime_person(info["desc"]):
        out.append("crime_person")
    if ty == "person" and crime_person_wd(info.get("signals")):
        out.append("crime_person_wd")
    if ty == "org" and crime_org(info["desc"]):
        out.append("crime_org")
    if crime_words(bn, la):
        out.append("crime_words")
    ruled = ("crime_person", "crime_person_wd") if ty == "person" else ("not_a_place",)
    if p["id"] in (TSAI_REVIEW_2DEC_PERSONS if ty == "person" else TSAI_REVIEW_2DEC_PLACES if ty == "place" else ()) \
            and not set(out) & set(ruled):
        out.append("tsai_review_2dec")
    return out


def validate_rows(rows, wd):
    """The ported validator over the rows of a names CSV (dicts with name, script, type, id, latin_is_spelling).
    Returns {check: [csv line numbers of the Bengali rows that fail it]} (line 1 is the header)."""
    bn_rows, la_rows = {}, {}
    for i, r in enumerate(rows):
        (bn_rows if r["script"] == "Beng" else la_rows)[r["id"]] = (i + 2, r)
    pairs = []
    for k, (line, r) in bn_rows.items():
        pairs.append((line, {"type": r["type"], "bn": r["name"], "latin": la_rows[k][1]["name"],
                             "spell": r["latin_is_spelling"], "id": k}))
    dup = {}
    for _, p in pairs:
        dup.setdefault((p["bn"], p["latin"]), p["id"])
    res = collections.OrderedDict((c, []) for c in CHECKS)
    for line, p in pairs:
        for c in pair_failures(p, wd, dup):
            res[c].append(line)
    return res


# ---------- command line: run the checks on a names CSV ----------
def load_screen(cache):
    """The P31 classes and English descriptions in a screen cache folder (the p31_*.json answers of ke2_names_bn.py)."""
    import json
    from pathlib import Path
    wd = {}
    for f in sorted(Path(cache).glob("p31_*.json")):
        for b in json.loads(f.read_text(encoding="utf-8"))["results"]["bindings"]:
            e = wd.setdefault(b["item"]["value"].rsplit("/", 1)[1], {"classes": [], "desc": "", "qids": []})
            if "cl" in b and b["cl"]["value"] not in e["classes"]:
                e["classes"].append(b["cl"]["value"])
            if "c" in b and b["c"]["value"].rsplit("/", 1)[1] not in e["qids"]:
                e["qids"].append(b["c"]["value"].rsplit("/", 1)[1])
            if "d" in b:
                e["desc"] = b["d"]["value"]
    return wd


def add_review_rows(wd, rows):
    """Merge the review answers into wd. rows: SPARQL bindings with item and either (kind, v) for a person (kind P1196 homicide,
    murder or capital punishment as the manner of death, P1399 convicted, P157 killed by) or s for a place (a structure class that
    the item reaches through P31/P279*)."""
    names = {"P1196": "homicide", "P1196-suicide": "suicide", "P1399": "convicted", "P157": "killed_by"}
    for b in rows:
        e = wd.setdefault(b["item"]["value"].rsplit("/", 1)[1], {"classes": [], "desc": "", "qids": []})
        if "kind" in b:
            lst = e.setdefault("signals", {}).setdefault(names[b["kind"]["value"]], [])
            v = b["v"]["value"].rsplit("/", 1)[1]
            if v not in lst:
                lst.append(v)
        elif "s" in b:
            lst = e.setdefault("closure", [])
            v = b["s"]["value"].rsplit("/", 1)[1]
            if v not in lst:
                lst.append(v)


def load_review(wd, cache):
    """Read person_*.json and closure_*.json of a review cache folder into wd."""
    import json
    from pathlib import Path
    for pat in ("person_*.json", "closure_*.json"):
        for f in sorted(Path(cache).glob(pat)):
            add_review_rows(wd, json.loads(f.read_text(encoding="utf-8"))["results"]["bindings"])
    return wd


def main(argv=None):
    """python ke2_names_bn_checks.py NAMES.csv SCREEN_CACHE [REVIEW_CACHE]: one line per check with the number of failing pairs;
    exit code 1 if any check fails. REVIEW_CACHE holds the P1196/P1399/P157 and structure-closure answers."""
    import csv
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3):
        raise SystemExit(main.__doc__)
    with open(argv[0], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    wd = load_screen(argv[1])
    if len(argv) == 3:
        load_review(wd, argv[2])
    res = validate_rows(rows, wd)
    for c, lines in res.items():
        print(f"{'FAIL' if lines else 'ok  '} {c}: {len(lines)}" + (f" (CSV lines {lines[:5]} ...)" if lines else ""))
    print(f"rows {len(rows)}, pairs {len(rows) // 2}")
    return 1 if any(res.values()) else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
