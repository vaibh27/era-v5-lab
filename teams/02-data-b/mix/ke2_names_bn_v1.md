# KE2 data request R4, Bengali: names with Bengali and Latin spellings

Data B's reply to KE2's Lab 5 request (design task 00), item R4, for Bengali. File: `ke2_names_bn_v1.csv`.
The Hindi, Tamil and other languages are answered by their own readers (G2 chat, 28 Nov).

## What is in the file

11,916 rows (5,958 pairs), 1,077,587 bytes, sha256 `60d56f4a858ae6322aa1509f590a5bd72066f5ed5f0e8a9f85d582d2aea31d49`.
Every entity or pair has two rows, one per spelling, linked by `id`. **Versions.** The first push (commit `a354d276`, 16,000 rows,
sha256 `1f062843…`) and the file at commit `f60fdc9` (16,000 rows, sha256 `cbd0cb76d3e0c08762687de7cb691df8b3d5f1966d8a2ea82041a3b7f04caf18`) hold
the same 8,000 pairs; the file at commit `0a82b665` (6,012 pairs kept, sha256 `2742d090…`) is the checked file before TSAI's review of 30 Nov, the file at commit `1936a2d6` (5,987 pairs kept, sha256 `eea17297…`) is the checked file after it and before the reviews of 2 Dec, the file at commit `7e7e3e91` (5,961 pairs kept, sha256 `a63d6d3f…`) is the checked file after the 2 Dec reviews, and **this file is the checked file after TSAI's re-check of 2 Dec 15:36, which removed three more persons.** Rajiv ran his validator on the f60fdc9 file (PR #969, comment of 30 Nov) and
found words that do not line up, hygiene errors, length ratios out of band, person " of " text, duplicates, place rows that are not
places, and crime rows. Every pair that fails one of the ported checks is dropped (both rows); **nothing is drawn to replace a
dropped pair, and no name is edited except the 14 joiner restores from Wikidata's own labels (see "Changes after the 2 Dec reviews")**, so every kept row is a row Rajiv saw (byte-identical to the same row at f60fdc9 apart from those 14 labels and the recount noted there), and each drop can
be read against his lists. The pairs dropped are in
`ke2_names_bn_v1_dropped.csv` (Wikidata id, type, reason; no name text).

| Columns | Meaning |
|---|---|
| `name,lang,script,type,source,licence` | KE2's six columns |
| `id` | Wikidata QID, or `<split>:<unique_identifier>` for Aksharantar; links the two spellings |
| `sitelinks` | Wikidata sitelink count: a rough measure of how well known the entity is (blank for Aksharantar) |
| `region` | `in_bd` when the item's citizenship (P27) or country (P17) is India, Bangladesh or British Raj, else `other` (blank for Aksharantar) |
| `count_bn_sample` | whole-word occurrences of the Bengali form in our two bn packs of sample v0 (`ind-bn-fw2`, `ind-bn-sangraha-v`, 21,533 documents); blank on Latin rows |
| `latin_is_spelling` | **every row is `true`** in this version: the pairs whose Latin form holds a generic English word that the Bengali form translates (rule below) were `false` and are now dropped. The column is kept so the schema stays the same as at f60fdc9. |

| Type | Pairs before the checks | Dropped | Kept pairs | Kept rows |
|---|---:|---:|---:|---:|
| `person` | 2,000 | 233 | 1,767 | 3,534 |
| `place` | 1,947 | 1,292 | 655 | 1,310 |
| `event` | 53 | 50 | 3 | 6 |
| `org` | 1,000 | 458 | 542 | 1,084 |
| `name_word` | 3,000 | 9 | 2,991 | 5,982 |
| all | 8,000 | 2,042 | 5,958 | 11,916 |

| Part | Rows | `type` | Bengali form | Latin form | Licence |
|---|---:|---|---|---|---|
| Wikidata entities | 5,934 | `person` 1,767 · `place` 655 · `event` 3 · `org` 542 (entities) | Bengali label (`bn`, `Beng`) | English label (`en`, `Latn`) | `CC0-1.0` (Wikidata data) |
| Aksharantar word pairs | 5,982 | `name_word` 2,991 (pairs) | Bengali word (`bn`, `Beng`) | Latin spelling (`bn`, `Latn`) | `CC0-1.0 (inferred)` (see the licence note) |

`event` rows are the 53 of the 2,000 sampled place-query entities that are an occurrence (war, battle, attack, massacre,
assassination, festival, tournament, ...); see "Events typed `place`" below; 3 of them are kept. The sample itself (which entities, which
names) is unchanged: the same 5,000 entities and 3,000 pairs as in the first push and at f60fdc9.

### Seen and unseen in our Bengali text

4,359 of the 5,958 Bengali forms never occur as whole words in the two bn packs (`count_bn_sample = 0`), so KE2 can
draw unseen names and seen names from one file. 2,092 of the 5,958 Bengali forms are longer than 32 bytes.

| type | region | unseen | seen | median words | median bytes |
|---|---|---:|---:|---:|---:|
| person | in_bd | 715 | 207 | 2 | 38 |
| person | other | 799 | 46 | 2 | 40 |
| place | in_bd | 273 | 126 | 1 | 27 |
| place | other | 203 | 53 | 1 | 24 |
| event | other | 3 | 0 | 3 | 44 |
| org | in_bd | 214 | 53 | 3 | 59 |
| org | other | 250 | 25 | 2 | 43 |
| name_word |  | 1,902 | 1,089 | 1 | 18 |

## Sources

1. **Wikidata** (query service, read 28 Nov 2026): items with a Bengali Wikipedia article, a Bengali label and an
   English label. **Only entities with a Bengali Wikipedia article are used**: every query holds the line
   `?a schema:about ?item; schema:isPartOf <https://bn.wikipedia.org/>` (a bn.wikipedia.org sitelink), and
   `test_every_entity_query_needs_a_bengali_wikipedia_article` checks that no query loses it (the event query too). An English Wikipedia
   article is not required (the Latin form is Wikidata's English label). This holds for the 5,000 sampled Wikidata entities
   (10,000 rows before the checks; 2,967 entities and 5,934 rows are kept, see "Checks that drop a pair"). It does **not** hold for the 3,000 Aksharantar pairs (6,000 rows): those are word pairs, not
   entities, so there is no article to require (see source 2). `person` = instance of human (Q5), 61,524 in the pool after the filters. `org` = instance of one of
   21 organisation classes (university, political party, company, newspaper, ...; list in `ORG_CLASSES`), 7,502 in
   the pool, one query per class (a single query timed out). `place` = has coordinates (P625) and is neither a person
   nor an org, 29,274 in the pool. Seeded sample: half `in_bd`, half `other` per type, drawn once; the checks drop pairs from that sample and nothing is drawn
   to replace them. `event` is a retag of sampled place rows (see below).
2. **Aksharantar** (`ai4bharat/Aksharantar` at `e418c1fc928d9f5393af33268472cf20c1891be8`, `ben.zip` sha256
   `4ab6edcc6ab556040d8f43ee75eec73cc25af0cf72d09e4650dab26b196d5fe7`): the word pairs whose `source` is `Wikidata`
   in the train and valid splits (18,596 distinct pairs after the filters), seeded sample of 3,000. Examples in the
   file: ক্লডিয়া / claudia, প্রাণকৃষ্ণ / prankrishna, রত্নায়েকে / ratnayeke.

**Filters.** Labels are NFC with single spaces. A Bengali form is kept only if every letter is in the Bengali block,
with no ৰ / ৱ (Assamese letters), no digit and no "(...)" disambiguator; a Latin form only if its letters are Latin
(the modifier letters ʻ ʼ ʾ ʿ allowed) with no "(...)". The pool counts above are after the filters, which dropped
4,266 Wikidata items for their Bengali label (mostly a disambiguator or a digit) and 171 for their English label.
Aksharantar pairs also need at least 2 Bengali letters and 2 Latin characters, which drops misaligned pairs such as
ব / b.

**Not used:** Aksharantar's `AK-NEI` and `AK-NEF` named-entity pairs (2,699 for Bengali). They sit only in the
test split, which is Aksharantar's transliteration benchmark, and a read of 25 found ordinary words among them
(স্পেশাল / special, অথোরিটি / authority).

**Licence note.** Wikidata's data is CC0: `licence` is `CC0-1.0` on the Wikidata rows (5,934 kept). For the kept 5,982
Aksharantar rows (6,000 before the checks) the column says `CC0-1.0 (inferred)`. We checked the card on 29 Nov
(`https://huggingface.co/api/datasets/ai4bharat/Aksharantar` at `e418c1fc`, and its README): the metadata says only
`license: cc` (no version), and the text gives a scheme, not a licence per source: "Manually collected data: CC-BY",
"Mined dataset (from Samanantar and IndicCorp): CC0", "Existing sources: CC0". The card does not name Wikidata in that
list. The paper does (Aksharantar, arXiv 2205.03018, read 29 Nov): §1 "The parallel transliteration corpora has been mined
from Wikidata, Samanantar ... and IndicCorp corpora" and "the Aksharantar benchmark and all data we created manually are
available under the CC-BY license, whereas all the mined data is available under the CC0 license"; §3.2 "Mining from
Wikidata" says the authors keep person and location entities and extract English-Indian language label pairs. So the
paper supports CC0 for the Wikidata-mined pairs (they are mined, not created manually), and it refines a
"Aksharantar is CC-BY" reading, which holds for its manual data and benchmark. It still does not give a licence row by
row for the Bengali Wikidata pairs, so the column says `CC0-1.0 (inferred)`: **inferred from the paper's rule, not
stated per pair** (TSAI's review of 29 Nov asked for the inferred note to stay). If TSAI or AI4Bharat settles these
pairs as CC-BY-4.0, one value changes in `AK_LICENCE` in `ke2_names_bn.py`, and these 5,982 rows are the ones to drop
or relicense. For context, `ke2_names_te.py` (#978) has `CC-BY-4.0` as the licence on its optional `--aksharantar` path;
that path is off by default, the committed Telugu CSV has no Aksharantar rows, and its md says Aksharantar was not used.
The `source` column (`aksharantar:Wikidata`) marks them.

## Translated words: the `latin_is_spelling` column

Rajiv's spot check of 20 random pairs found 6 translations (White Horse Temple, Falklands War, Red University
Building, Institute of Sindhology, Bangladesh Rifles Welfare Council, Dartmouth College), and Shankar's review counted
about 811 of 2,000 place and 452 of 1,000 org entities with a generic English word in the Latin form (a Latin-only
check). The f60fdc9 file kept every pair and added this column. **In this version the `false` pairs are dropped** (Shankar's review asked for the translated pairs to go with a word rule and a count, or the column; Rajiv's validator and #1013 drop them), and the column stays, every row `true`, so the schema is the same.

**Rule** (`latin_is_spelling()` and `GENERIC` in `ke2_names_bn.py`, 147 English words, 186 English-Bengali entries, 159 distinct Bengali words). A pair
is `false` when BOTH hold:

1. the Latin form contains a generic English word of the list (temple, mosque, university, college, school,
   institute, council, party, museum, airport, river, district, island, war, battle, massacre, assassination,
   festival, geography, team, nuclear, power, plant, authority, department, empire, republic, movement, ... plus a
   few adjectives that Bengali translates: national, international, government, high, north, new, red, white, ...), whole word, case-insensitive, a plural ignored (`Mosques`, `Universities`, `Churches`, `Women`); AND
2. the Bengali form contains a Bengali word that translates it (মন্দির for temple, যুদ্ধ for war and battle,
   বিশ্ববিদ্যালয় for university, মহাবিদ্যালয় for college, পরিষদ for council, ...), as a whole word, with or without
   a case ending (-র, -ের, -ে, -য়, -তে, -কে); for three words (মন্দির, মসজিদ, যুদ্ধ) also at the end of a compound
   (কালীমন্দির).

A generic word that Bengali **spells out** is not on the list, so its pair stays `true`: station / স্টেশন, club /
ক্লাব, bank / ব্যাংক, union / ইউনিয়ন, stadium / স্টেডিয়াম, park / পার্ক, metro, tower, hotel, company; corporation is listed only with নিগম, so কর্পোরেশন stays `true`.
This is why the rule needs both sides: a Latin-only check would mark Notre Dame College / নটরডেম কলেজ, which is a
spelling. The rule was derived by listing the most frequent English words in the place and org labels, and for each
the Bengali words that co-occur (for example college: of the 88 place, org and event rows with "college" in the Latin, 83 have কলেজ and 5
মহাবিদ্যালয়; so only মহাবিদ্যালয় is listed); the full list is `_G` in the script. It is applied to every Wikidata entity (a person label such as "Louis
XIV of France" has no word of the list, so persons stay `true`) and the Aksharantar pairs are always `true`.

**Result** (pairs of the f60fdc9 file, before the drop):

| type | entities | `latin_is_spelling` = false | true | Latin-only generic-word hits with the same list |
|---|---:|---:|---:|---:|
| place | 1,947 | 588 | 1,359 | 735 |
| event | 53 | 47 | 6 | 48 |
| org | 1,000 | 234 | 766 | 464 |
| person | 2,000 | 0 | 2,000 | 3 |
| name_word (Aksharantar) | 3,000 | 0 | 3,000 | not checked |

The six pairs of Rajiv's spot check were all `false` (Q1264618, Q48249, Q2075319, Q6040857, Q140673457, Q49116; they are dropped, a test of the rule holds them). **Limit.** `true` meant "no translated generic word of the list
was found", not "verified spelling pair": a name translated without a word of the list stayed `true` (Books Kinokuniya / কিনোকুনিয়া বইয়ের দোকান), and so did a pair whose labels
differ in an extra, missing or different word. The word-alignment check of this version is the answer to that: 505 of the 2,131 place, org and event pairs that were `true` fail it and are dropped. What is left is the
alignment check's own limit: a translation whose skeleton matches by chance, or a mismatch inside the 0.66 threshold, can still pass, and a Bengali reader's check of the place, org and event rows is still needed.
The 3,000 `name_word` pairs were filtered by Aksharantar's own validator (paper §3.2) and 2,991 are kept.

## Checks that drop a pair

**Rule.** After the sampling, a pair is dropped (both of its rows) when it fails any one of the checks below. Nothing is
drawn to replace it, no name is edited (no stripping of a description after a comma; the one exception is the 14 joiner restores of the 2 Dec review), and the order of the kept rows is the
order of the f60fdc9 file. 2,042 of the 8,000 pairs are dropped, 5,958 kept. The checks are in
`ke2_names_bn_checks.py` (run it on a CSV: `python ke2_names_bn_checks.py ke2_names_bn_v1.csv <wikidata-cache-2026-11-30> <wikidata-cache-2026-12-02>`), ported from Rajiv's `ke2_validate.py` of #1013 (the hi/sa/mr names list, read at its head
81570b64): his thresholds and word lists are kept (TH 0.66, MERGE_TH 0.9, ratio 0.6 to 2.6, STRUCTURE_CLASSES, PLACE_RE, NOT_PLACE_RE, the crime
and victim classes, the crime label words), and what had to be adapted from Devanagari to Bengali is listed in the header of the module. #1013 has no
Bengali-to-Latin letter map: the one here (`BN`, `bskel`, `lskel`) is new. It reduces both sides to a consonant skeleton
(vowels, h and y dropped; kh gh ch th dh bh ph jh fold into their plain letter; ক খ k, চ ছ c, শ ষ স s, ব ভ and Latin v w b, ড় ঢ় r, ঙ ঞ ণ ন ং n, য j but y after a halant, ক্ষ ks, জ্ঞ jn/gy, ৃ r; a nukta letter in its precomposed form U+09DC, U+09DD or U+09DF reads as the letter plus nukta) and
compares the two words with `SequenceMatcher`, taking the best of the spelling variants of the Latin word. #1013's modes are dny/gy/jn as G, g before e or i as j, m before a consonant as n, v or w between vowels dropped and b as v (here v and w fold to b for every word); our g rule also covers y. Added here: an initial w dropped, ng as n, and s said as z (House হাউজ, Lisa লিজা), w as a vowel (Dowd দাউদ), th written স (Harith হারিস), Italian c before i or e written চ (Lucio, ricci), ch as k (Technology), a silent gh (Hugh), wh as h (Who), -tio as শি (Horatio), v as f (van ফন) and an initial x as z (Xoom জুম). Besides the skeleton: the Latin
word "of" matches অব, অফ or অভ and "the" matches দ্য, দি, দা or দ; a regnal numeral may stand before the name in Bengali and after it in Latin (দ্বিতীয় চন্দ্রগুপ্ত, Chandragupta II) when the two agree; a Persian "-e-" (Ulema-e-Hind) is read as written on the word before it; an
all-capitals Latin token (HSBC, GPH, FC, PWD, also written H.S.B.C.) matches the Bengali spellings of the English letter names written together (এইচএসবিসি) or apart; a Bengali letter-name initial (জে) is no match for a whole Latin name (Joseph), and a Bengali vowel letter (আ) matches an initial vowel (A).

| Check | Rule | Pairs that fail it | Pairs dropped by this check alone |
|---|---|---|---:|
| `translated_word` | the Latin form holds a generic English word that the Bengali form translates (the old `latin_is_spelling` = `false`) | 869 (place 588, event 47, org 234) | 9 |
| `not_word_aligned` | every Latin word must line up, in order, with a Bengali word (consonant skeleton with the spelling variants below, TH 0.66; one word against two or three joined words only at 0.9; a Latin initial must match an initial; an all-capitals token matches the Bengali letter names written together) | 1,549 (person 186, place 876, event 50, org 435, name_word 2) | 388 |
| `hygiene` | a comma, apostrophe, "&", dash, digit or any character outside the Bengali block (Bengali form: letters, marks, ZWJ/ZWNJ, space, dot, hyphen) or the Latin letters (Latin form: letters incl. ʻ ʼ ḥ, space, dot, apostrophe, hyphen); double or edge space, not NFC, double dot, danda, a dot written as zero, space before a dot | 214 (person 25, place 126, event 3, org 60) | 33 |
| `length_ratio` | Latin letters / Bengali characters (spaces left out) outside 0.6 to 2.6, glued capital initials (JRD, TATA) exempt | 133 (person 23, place 72, event 1, org 30, name_word 7) | 11 |
| `person_of_text` | `person` Latin form with the word "of" (Louis XIV of France, Pittacus of Mytilene) | 9 (person 9) | 0 |
| `regnal_number` | the numerals of the Bengali form (ordinal words প্রথম ... বিংশ) and of the Latin form (Roman or 1st/2nd) differ | 18 (person 10, place 4, event 4) | 0 |
| `duplicate` | the same Bengali and Latin form as an earlier pair: the first pair is kept, the later one is dropped | 1 (person 1) | 1 |
| `not_a_place` | `place` row that fails #1013's place gate: it needs a P31 class that is a place class (PLACE_RE, plus the added units) with no not-place word, and no class may be a structure (road, street, dam, museum, building, station, airport, tower, monument, palace, mausoleum, venue, stadium, arena, ...), power plant, brothel or madrasa; a class in no list (a lander, a trademark, a tram stop, a hotel, a bare shrine) is no place class; gate, city wall, fort, fortress, castle, minaret, tower, market cross, cathedral and all religious buildings (mosque, masjid, temple, mandir, church, chapel, basilica, shrine, tomb, mausoleum, dargah, gurdwara, synagogue, pagoda, monastery, matha, stupa, vihara) are structures, and so are the other structure classes of #972; a festival, a recurring event and an organisation are no places; with no P31 the English description must name a place | 857 (place 857) | 377 |
| `crime_event` | `event` or `place` row whose P31 classes name a crime (killing, murder, massacre, assassination, attack, bombing, hijacking, terrorist incident, mass shooting, rape, war crime, lynching, kidnapping, abduction, riot, any `-cide` word such as parricide or regicide except suicide, and any class holding the word crime) | 16 (event 16) | 0 |
| `crime_person` | `person` row whose English Wikidata description says terrorist, jihadist, militant, insurgent, hijacker, gangster, mobster, mafia, pirate(s), terror suspect, suspected terrorist, serial killer, murderer, rapist, assassin, assassinated, murdered, war criminal, convicted, executed for / tried and executed, killed by or in a bomb or attack, a victim of a murder or other crime, or involved in an assassination | 15 (person 15) | 7 |
| `crime_person_wd` | `person` row whose Wikidata statements say homicide, murder, capital punishment or suicide as the manner of death (P1196, also a subclass), any conviction (P1399) or any killer (P157) | 34 (person 34) | 23 |
| `crime_org` | `org` row whose English Wikidata description names a militant, terrorist, insurgent, jihadist, guerrilla or separatist organisation, group, movement, front, network, faction, force or outfit (up to three words in between), or an armed group or organisation; a description with anti-/counter- terrorism, victims of, police, army, armed forces, border guard, task force, liberation war, freedom fighters, resistance, war of independence or 1971 is never a crime organisation | 1 (org 1) | 1 |
| `tsai_review_2dec` | fallback only: one of the 22 person ids (19 of 2 Dec 08:24 and 3 suicides of 15:36) and 6 place ids that TSAI named, for a row that no rule caught (none) | 0 () | 0 |
| `crime_words` | #1013's crime label words on every row: Bengali হত্যা, হত্যাকাণ্ড, গণহত্যা, ধর্ষণ, কাণ্ড, মামলা, অপহরণ, খুন, দাঙ্গা; Latin murder, killing, death of, rape, massacre, case, lynching, victim, kidnapping, assassination of, riot | 15 (event 14, org 1) | 1 |

A pair can fail several checks, so the third column does not add up to 2,042; the drop log lists all the checks a pair fails,
joined with `+`. The checks that need Wikidata data (`not_a_place`, `crime_event`, `crime_person`, `crime_person_wd`, `crime_org`) read the P31 (instance of)
class labels and the English description of each of the 5,000 sampled entities, fetched once from QLever
(`https://qlever.dev/api/wikidata`, which the old `qlever.cs.uni-freiburg.de` address redirects to), 200 ids per query,
25 queries (`p31_query()` and `wikidata_screen()` in the script). The answers are cached in a new folder, `wikidata-cache-2026-11-30`
(next to the 26 answers of 28 Nov, about 1.8 MB, in `sourav-dhar`'s data folder, not in the repo); with them the build is byte exact. sha256 of each:

| File | Bytes | sha256 |
|---|---:|---|
| `p31_000.json` | 139,875 | `76607cecb568de75dcd3e952d216dd5a1170b5ccf22a6665fd2259fdcc858593` |
| `p31_001.json` | 99,347 | `52ed9724cf73c703498cf4d154ca6cd1aa6f316470292676d3290cb6cb56ed3b` |
| `p31_002.json` | 90,465 | `6b9536874ed424139af2d95f515902bcaa4e768fb489e8dc9a5de46ba90ab7c5` |
| `p31_003.json` | 82,580 | `707e2d2564e9b3299d1bba056c3c3a099541d8891c81bac209d0fe2119b595e8` |
| `p31_004.json` | 85,923 | `c8207f82de1a4ddc83a113600cf3a98bf8ce24c3cbe65fb4550dc1d00e1b86c0` |
| `p31_005.json` | 85,006 | `6b26cb69b543b5ce50bab4a768562d524538271d16203d489d79d4906417206e` |
| `p31_006.json` | 70,283 | `0c4ae6367cdc3f2746236deb424ecee9aa39ea4493bc254d7c4413b8a9890385` |
| `p31_007.json` | 70,744 | `153c53bdf04fe467000495a62342e418c5e0ba570b2479e513a65ee077396f24` |
| `p31_008.json` | 67,083 | `11888a6375d36145828805432d4773de315ea4f0251b3af57bce60abeb76aa94` |
| `p31_009.json` | 63,264 | `7629b2624a30b342b0e0af7aa0c50c5460e504bbb0d65cec8569e7592e7b02da` |
| `p31_010.json` | 61,853 | `c91bb23c04141a51142df8f50b2871bea3ccdcc6473fb083ed649adc9cfa1e54` |
| `p31_011.json` | 67,811 | `97e3a3578d86e1bd5240a66531d64ffa5f04fc60e5c5e94e876fdbde57577361` |
| `p31_012.json` | 62,203 | `2815944eb060e629caf9724934c3404ca7b6ce784095580d51c04ea59e007d45` |
| `p31_013.json` | 61,067 | `06ed4052f95253c92e0972bb04151ceeb4671dd30d609946df56929e0273f416` |
| `p31_014.json` | 65,181 | `c31db69b5b50d6b3c5b13ee91c7309fde2cb3f7f4060750ba64291814ce79245` |
| `p31_015.json` | 62,078 | `85d301d8d57306f61172c06f72ac79bca8e3ca65d972edb57cb08ae525df1fe2` |
| `p31_016.json` | 63,112 | `44f751995f69ebe1ad4feb6d54c10da757684f79acf3ed9b5a1b23d98736f563` |
| `p31_017.json` | 61,973 | `a37aa0e83bbdae0a88f22e1c71677f682f7a526646d9dee484756e7310e92f38` |
| `p31_018.json` | 59,676 | `a55e87cdfcd32a177d5bf6fa18c542ac25aa9c43eeda9128b03f25e5a0ee725c` |
| `p31_019.json` | 64,111 | `b25a656cd5eafe567f97b454fcee57b70393e9f8d864739a2c521ba2d59d7030` |
| `p31_020.json` | 60,412 | `875d2ad55b282943e154365524b5215b757ca0b10f68353a6c5f5ab1d25775d9` |
| `p31_021.json` | 61,140 | `5b18db3c64df1adbc1500cd162ece5bc87df94dfadccb5e5dc84a45ca2be3505` |
| `p31_022.json` | 58,827 | `ac7d9f06474b1663017db94643a5f702e72413ebc0aba0ef20ac40ca62bf1925` |
| `p31_023.json` | 58,813 | `92b913f604fb3df84baf55dbccb9a47059b6714769e145e934075ecdf4ef37e9` |
| `p31_024.json` | 58,401 | `a8a04f6335a73123251e21a0d9822f2f8ebf234e864fe393386298f3de8c9557` |

**The place gate (ported from #1013, with additions).** #1013's `place_ok` passes a row only if a P31 class matches `PLACE_RE` and none matches `NOT_PLACE_RE`, and its `STRUCTURE_CLASSES` then drop
roads, dams, museums, buildings, stations and the like. Here the gate is the same, with these changes. (1) `PLACE_RE` is #1013's text, and `PLACE_EXTRA_RE` adds what it lacks for Bengali data: union council, upazila, union of Bangladesh,
ward, mouza, mahalla/mahalle, para, district, division, county, commune, prefecture, province, municipality, capital, state, country, nation, republic, kingdom, empire,
colony, personal union, ancient civilization (read as a historical state), uzlah, bantustan, haor, sea, plateau, oceanic trench, islet, strait, archipelago, peninsula and a few other geographic features; no structure is in this list (a gate, a kasbah, a dzong, a Sufi lodge, a market cross and a ruin are not places here). "country", "nation" and "quarter" are whole class words there ("country house" has no place class, nor do "headquarters", "religious denomination" or a micronation). Thanas are not in the list: they reach building through P279* and are dropped (TSAI's review of 2 Dec, see below). Without these units, #1013's test as it stands would fail all 114 union councils and 31 upazilas of the sample (89 and 29 of them are kept). (2) An item has several P31 classes, so the rule is: at least one
class is a place class and no class is a structure class; one structure class is enough to drop the item (an archaeological site that also has a museum class goes, as in #1013: Herculaneum). (3) A class that is in no list is no place class: a lander, a trademark, a tram stop, a hotel, a casino, a cinema, an opera house, a concert hall, a mall,
a watermill, a military base, a flood barrier and a bare shrine (not in #1013's PLACE_RE) fail. Gate, city gate, city wall, fort, fortress, fortification, castle, minaret, tower, market cross and cathedral are structure classes, so they are dropped even though #1013's PLACE_RE has fort, minaret and tower words and its `city` pattern would let a city gate pass.
Religious buildings are structures, by TSAI's review of 30 Nov on #969 (this overrides #1013, whose PLACE_RE keeps mosques, temples, churches and tombs): any class with the word mosque, masjid, temple (also temple complex), mandir, church, chapel, cathedral, basilica, shrine, tomb, mausoleum, dargah, gurdwara, synagogue, pagoda, monastery, matha, stupa or vihara drops the item, even with a place class beside it; a holy city, a sacred place and a pilgrimage site, which are no buildings, stay places. The structure classes of #972, the English R4, are covered too (see "Changes after TSAI's review"). Stadiums, cricket grounds, pitches, arenas and sports complexes are structures (the venue class of #1013), so they fail, whether or not another class would pass.
(4) College town, university town, union council, market town, municipal and city council, school district and sacred place are read as places although they hold a word of the not-place list; trade, labour and student unions are not.
(5) No P31: the English description is read, up to its first "in", "of", "at", "near", "on", "under" or "from", and must name a place class (settlement, village, town, union, upazila, lake, river, pond, waterfall, cave, forest, island,
mountain, archaeological site, park, ...) and no structure or not-place word (a shrine, a fort and a castle fail). Six of the 20 items with no P31 pass: Betagi and Hatia ("Urban settlement in Bangladesh") and an archaeological site are kept; a cave, a waterfall and a forest beat (Q65317795) also pass the gate but are dropped by the alignment check. It drops a shopping mall, a college and a brothel complex. 

**What the place gate drops.** `not_a_place`: a place item with no P31 and no place description (14), a structure class (366: stations, museums, buildings,
airports, palaces, mausoleums, cathedrals, towers, monuments, venues, stadiums), a religious building (175: mosques, temples, churches, tombs, ...), a structure reached through a subclass or a class QID, P31/P279* (structure via subclass, 70: thanas, a cantonment town and the like; 2 Dec), educational institutions (100), languages (13), "geography of" (10),
rapid transit (11), restaurants, shopping centres, clubs, hotels, a brothel and similar (22), power plants (3),
and everything else with no place class: international organisations, companies, publishers, landers, trademarks, theatres, military bases (73).

**Error rates of the place gate.** Read by the recheck and by me: among the 655 kept place pairs, about 1% are non-places (the Minoan civilization, which passes only on the class "ancient civilization", read as a historical state so that Urartu, also a "historical country", is not the only state kept; a culture is no place, so this is a known false keep). Among the dropped place pairs, about 1 to 3% are real places: a read of 100 `not_a_place` drops found the Parthenon (a "religious building ruin", caught by the building word), Herculaneum (a museum class, #1013's rule) and an esplanade (the class "esplanade"); the recheck also found a sea bank caught by #1013's "bank" word, a sea stack, a neighbourhood with a wrong P31 and two places with no Wikidata data. Sea, plateau, oceanic trench and islet (and strait, archipelago, peninsula, reef and atoll) are place classes: 10 items pass the gate on these classes alone (five seas, the Deccan Plateau, the Puerto Rico Trench, an island with an islet class and two straits, the Sunda Strait and the Strait of Tiquina), and none of the 10 is kept: all fail alignment.
`crime_person` reads the English description (the Wikidata statements are read by `crime_person_wd`, 2 Dec): terror suspects and people tried and executed for a crime are dropped, people merely accused of an ordinary crime, politicians and people
killed in other ways are not dropped by the description alone. `crime_person_wd` then drops a person whose Wikidata manner of death is homicide, murder, capital punishment, suicide or a subclass of one of them (Q310247 is an extrajudicial killing, a subclass of homicide; suicide is dropped to match the #978 ruling, TSAI 2 Dec 15:36), who has a conviction (P1399) or who has a killer (P157); the description words are #1013's (terrorist, gangster, convicted, assassin, rapist, serial killer, mafia, crime victim) with jihadist, militant, insurgent, assassinated,
murdered, executed for, tried and executed, pirate(s), terror suspect, suspected terrorist and killed by or in a bomb or an attack added. `crime_person_wd` reads the manner of death (P1196: homicide, murder, capital punishment, suicide or a subclass), the convictions (P1399) and the killers (P157). `crime_org` reads the description of an `org` row and drops a militant, terrorist, insurgent, jihadist, guerrilla or separatist organisation, group, movement, front, network, faction, force or outfit, or an armed group or organisation, unless the description holds anti-/counter- terrorism, victims of, police, army, armed forces, border guard, task force, liberation war, freedom fighters, resistance, war of independence or 1971 (so a counter-terrorism force, a victims' support group and the liberation-war fighters stay); `paramilitary` is not a word of this check (the volunteer wing of a legal mass organisation would be dropped by it). `crime_words` is #1013's CRIME_DEVA and CRIME_LAT (Bengali words for killing, rape, case, kidnapping; the Latin words) ported and run on every row; it flags 14 events and one org. Eleven of the events are crime events that the class check already drops; the other three are not crime events (a suicide and two items whose P31 is "death", flagged by the words "death of") and other checks drop them too. The one org is a band whose name holds a crime word, the only pair that this check drops alone. Persons with no English description are not screened by the description-based crime screen: 37 of the kept person pairs have none (and 20 of the kept org pairs). `person_of_text` and `regnal_number` are separate checks so the drop log shows which. The
Latin "no space after a dot" rule of #1013 (M.A. Jalil, F.C.) is **not** applied: those are accepted Wikidata spellings, this
file drops and never edits, and Rajiv's run on this file did not list it (32 pairs of the f60fdc9 file have it, and 8 of them are kept here and would be dropped by that rule alone).

**Drop log** `ke2_names_bn_v1_dropped.csv`: columns `qid,type,reason`, 2,042 rows, one per dropped pair, sha256 `b172ce0a1dfb73fab7447f47da93d19f4aad1e2266b7bf2786584937a6f6502b`. The `qid` is the Wikidata id, or the Aksharantar
`<split>:<unique_identifier>`. The log holds no name text at all, for any row (a test checks this), which is stricter than #1013's log (name text for non-crime rows). No
crime or victim name, and no real Wikidata description or class list of a crime or victim item, is left in any file of this PR (the tests use made-up ones of the same shape).

### Comparison with Rajiv's numbers

| Rajiv's category (f60fdc9) | His count | Ours | Note |
|---|---:|---:|---|
| 1. words do not line up | 1,608 (person 193, place 862, event 50, org 496, name_word 7) | 1,549 (person 186, place 876, event 50, org 435, name_word 2) | 693 of ours are marked `true`; his 753 |
| 2. hygiene | 224 | 214 | comma in the Bengali 141 (his 141), comma in the Latin 74 (74), apostrophe in the Bengali 22 (22), "&" 19 (17), dashes 7 (5) |
| 3. length ratio out of band | 129 | 133 | 7 of ours are Aksharantar pairs |
| 4. person " of " | 9 | 9 | same |
| 4. regnal | 5 | 18 | see below |
| 5. duplicate pair | 2 | 1 | the later of his two pairs; the first is kept |
| 6. place row is not a place | 162 | 857 | 366 by the road/dam/museum/building/station/stadium rule of #1013, 175 religious buildings (TSAI, 30 Nov), 70 structures via P279* (TSAI, 2 Dec); 246 other |
| 7. crime events | 15 | 16 | one more than his list |
| 7. crime persons (description) | 9 | 15 | his 9, and 6 more by the wider description words |
| (crime persons by Wikidata statements, 2 Dec) | not counted | 34 | P1196, P1399 or P157 |
| (crime organisations) | not counted | 1 | an org described as a militant, terrorist or armed group |
| (translated word, the old `latin_is_spelling` = `false`) | not counted | 869 | dropped by decision, see above |
| (#1013's crime label words) | not counted | 15 (event 14, org 1) | 11 of the events are crime events; the other 3 are not (a suicide and two items whose P31 is "death") and other checks drop them; the one org is a band whose name holds a crime word |

**Reading the table.** Every example Rajiv names is caught (the 7 alignment examples, Charles IV, Baden-Powell, Poros, the al-Idrisi name, Louis XIV of France, Faisal I of Iraq, Pittacus of Mytilene,
David Howell, Mosharraf Hossain twice, the six place examples at his lines 4030, 4604, 4984, 5914, 6740, 7164, his three crime events at 4622, 4714, 4934 and all nine crime persons at 80, 716, 730, 1124,
1228, 1262, 2900, 3808, 3926; the tests hold the non-crime ones, and the crime ones with made-up names, class lists and descriptions).
**Alignment.** Ours is now lower than his (1,549 against 1,608), and 388 pairs are dropped by alignment alone (the count of drop-log rows whose only reason is `not_word_aligned`; the check itself also fires on 1,161 pairs that other checks drop too). The error rates were measured by the recheck by reading 100 pairs of each kind: false drops, real spelling pairs that the check drops, are about 7 to 9% of the alignment-only drops, and false keeps, wrong pairs that the check lets through, about 1 to 2% of the kept pairs. The false drops are of kinds, not of names: a Spanish j said h, a German z said ts, French silent letters, a Chinese name written in the Bengali way, a d/t swap. The false keeps are a Bengali surname against its anglicised form that scores at exactly the 0.667 boundary, and a translated word that happens to share a skeleton ("civilization"). **TH 0.66 is #1013's, kept for parity**; pairs that score exactly 0.667 include some wrong ones. I did not add a Spanish j-as-h or a German z-as-ts spelling variant (a d/t swap and a j/h swap that I tried let translations through in a 30-pair read, so I removed them), and I left TH alone; they are documented here as the known limits.
**Place** (162 against 857): his count is the non-place classes; the
#1013 structure rule (stations, museums, buildings, roads, dams, stadiums, ...) that TSAI asked for adds 366, TSAI's rule for religious buildings 175 more and the P31/P279* closure 70 more, and the rest (246) is his kind of row
with every class family counted (universities as well as colleges and schools, publishers, international bodies) plus the classes that are in no list, which the positive gate now drops (landers, trademarks, hotels, theatres, military bases). **Regnal** (18 against 5): #1013's numeral rule applied to all types and to
"1st Baron", "I" before a word and ordinals; none of the 18 is dropped by it alone (the other checks already drop each of them), so his 5 may be a subset. **Crime events** (16 against 15): the same classes, one more event. **Crime persons**: his 9, and 6 more that
the wider words catch (a jihadist, a militant, an MP killed by a bomb, a sailor executed for piracy, "pirates", a terror suspect). **Crime organisations** (1): an Islamist militant organisation. **Length ratio** (+4): 7 of ours are Aksharantar word pairs; his alignment count has the same 7. **Where ours is lower: hygiene (214 against 224).** His five kinds match ours exactly for the comma in the Bengali, the comma in the Latin and the apostrophe, and are a little lower
for "&" and dashes; the union of the five kinds is 203 pairs here, and 11 more pairs fail on other characters (digits in a Latin label such as a year, ə, "+", "!", "/"). We cannot say which 10 pairs bring his total to 224; we did
not add the lowercase-word rule of #1013, which is about capitalisation, not Bengali text. **Translated words** (not in his list): the old `latin_is_spelling` = `false` pairs, 869, are dropped by the decision above. Of the
alignment fails, 693 are marked `true` against his 753 ("which they can't be"), and 856 `false`; none is kept.

## Changes after TSAI's review (30 Nov)

TSAI's change request on #969 (30 Nov 16:23 UTC, head `0a82b665`): "Built structures are still places": 22 kept place rows were
religious buildings (14 mosques, 7 Hindu temples and Angkor Wat), plus a festival and an organisation. Done here:

- **Religious buildings are structures.** A class with the word mosque, masjid, temple, mandir, church, chapel, cathedral, basilica,
  shrine, tomb, mausoleum, dargah, gurdwara, synagogue, pagoda, monastery, matha, stupa or vihara (also "temple complex") drops a
  place row, as every other structure class does. The rule follows TSAI's review, not #1013 (whose PLACE_RE keeps them); the md's
  earlier "religious buildings are kept as in #1013" is gone. All 25 place rows with a religious-building class are dropped, which
  covers every row TSAI named. By kind: 14 rows with a mosque class (three of them with a tomb or shrine class beside it); 7 rows with a
  Hindu temple class, namely Mahavir Mandir, Angkor Wat (which also has Buddhist temple and temple complex classes), Uthralikavu Pooram
  and the Hindu Temple Society of North America (the last two carry only a Hindu temple class) and 3 more; a temple complex (Abu Simbel);
  a rock-cut cave temple (a temple class with a cave class); a Chinese temple; and a matha (a Hindu monastery).
- **Festival, event and organisation.** The two rows TSAI names (a temple festival and a temple society) carry only the Hindu temple
  class, so they are dropped by the temple rule; a place row is now also dropped when a class is a festival, fair, carnival,
  recurring or annual event, organisation, non-profit or society, or when its description begins with a festival, fair, carnival,
  society, association or club (reason `not_a_place`). No other kept place row has such a class or description.
- **#972's structure classes.** `teams/01-data-a/ke2/names_en.py` of #972 (merged 30 Nov) lists building, road, highway, dam,
  museum, railway station, station, airport, religious building, mosque, abbey, monument, tower, castle, castle ruin,
  fortification, fortress, fort, city gate, wall, separation barrier, cordon, concentration camp, destroyed building or structure and
  ecclesiastical district, and excludes humans, ministries, titular sees and military bases. Its text also calls built structures (Q811979) no places, but its `NOT_PLACE` tuple does not hold that class (only its `NOT_ORG` does); the list here holds Q811979 as well. The structure list here now covers
  all of them, by class label words and by the P31 class QIDs of the cache (`NOT_PLACE_QIDS`). Until the 2 Dec reviews the cache held the direct P31 only, so a subclass whose label has none of the words above was
  not matched. P31/P279* is now read for #972's structure classes too (`closure_*.json`, see "Changes after the 2 Dec reviews"), as #972 does, and the 30 Nov
  figures below are those of that day: no kept place row was dropped by a QID alone then.
- **Counts (at `1936a2d6`).** Kept pairs 6,012 → 5,987 (place 686 → 661); `not_a_place` 663 → 833; no other check changed.
  The CSV had 12,024 rows at `0a82b665` and 11,974 at `1936a2d6`; the drop log had 1,988 rows and 2,013 at `1936a2d6`. The 2 Dec section gives the numbers of this file.
- **Follow-up proposed by TSAI:** one shared Data B `ke2_validate.py` for all languages, with one place-class list and one crime screen, run in CI on every `ke2_names_*` file; the structure and crime lists here are written to be moved into it.

## Changes after the 2 Dec reviews

Two reviews of 2 Dec on #969 (head `1936a2d6`), both done here.

**TSAI (2 Dec 08:24 UTC): crime screen and buildings.** A crime screen of the kept persons found 14 Wikidata ids on homicide, murder or
capital punishment, 6 convicted (one of them also on the first list) and 2 killed by (both also on the first list), 19 ids in all, and 6
kept places had the class building; he asked to remove them all. What the rules were missing:

- **Persons.** The description screen only reads the English description. The Wikidata statements say more: the manner of death (P1196)
  is homicide, murder or capital punishment (or a subclass of one of them; suicide was added on 2 Dec at 15:36, below), a conviction (P1399) or a killer (P157). New check
  `crime_person_wd`: a person with any of these three is dropped. P509 (cause of death) is not used. P1399 and P157 count whatever
  their value (a conviction for a political offence too).
- **Places.** The class `building` is not the direct P31 of these rows (it is `thana of Bangladesh` for five and `cantonment town`
  for the sixth); it is reached through P279*. The place gate now also reads the structure classes of #972 (building, monument, castle,
  military base, ...) through P31/P279* (`closure_*.json`), not only the direct P31. Built structure (Q811979) is left out of the
  closure query, because its subclass tree holds parks and gardens (a first run with it dropped five more rows, parks, gardens, a tea garden and a
  pilgrimage site, which were put back); a direct P31 of Q811979 still counts.
- **Jericho and the monument branch.** The closure reaches monument through tell, mound and monument, which dropped a real inhabited city (city and tell classes) in a first run. An item with a settlement class as a direct P31 (city, town, village, municipality, human settlement, big city, metropolis) now ignores the monument the closure reaches; it is not exempt from building or military base, so thanas and cantonment towns, which TSAI listed as buildings, are still dropped. The exemption changes 0 other rows.
- **Suicide (TSAI, 2 Dec 15:36 UTC, head `7e7e3e91`).** To match the #978 ruling, a manner of death of suicide (Q10737, or a subclass) is dropped like homicide: the person query has a fourth branch for it (kind `P1196-suicide`) and `crime_person_wd` counts it. The rule catches the three ids TSAI named (Q24334, Q149136, Q189147) by itself, the fallback list holds them too (it caught none), and **it drops nothing else**: the kept persons go from 1,770 to 1,767 and the pairs from 5,961 to 5,958 (11,922 to 11,916 rows). The cache names of the person and closure answers now include a hash of the query text, so an answer to an older query is never read.
- **Result.** **All 25 of the ids named (19 persons and 6 places) are caught by the rules on their own (the three suicides come on top, also by rule).** The explicit list
  (`TSAI_REVIEW_2DEC_PERSONS`, `TSAI_REVIEW_2DEC_PLACES`, reason `tsai_review_2dec`) is a fallback for a row that no rule caught; it
  caught 0 rows. The rules catch 1 further kept row: Q310247 (person, `crime_person_wd`: manner of death P1196 a subclass of homicide). No name of any dropped crime row is in any file.

**Shankar (2 Dec 08:28 UTC): the ZWJ and ZWNJ.** The query services (`query.wikidata.org` and QLever) drop U+200C and U+200D from labels, and
the build read its Bengali labels from them; the items' own labels keep the joiners. New build step: after the checks, the labels of the
kept Wikidata items are read with `wbgetentities` (`props=labels`, `languages=bn|en`, 50 ids per call; `labels_*.json`), and the row's
label is replaced by that label **only where the two differ solely by U+200C or U+200D** (both NFC and single-spaced first; NFKC is never
used). Result: of 2967 kept Wikidata Bengali labels, **14 are restored** (CSV lines 108, 194, 308, 1032, 1686, 1788, 2894, 2970, 3672, 3698, 3714, 4898, 4900, 5432), 2953 are equal and
0 differ in another way. English labels: 2966 equal, 0 with a joiner, 1 that differs by another invisible character
(a left-to-right mark in the English label of one organisation; reported, not changed). `count_bn_sample` is recounted for the restored
labels, and every restored pair is checked again (alignment, hygiene, ratio, ...): 0 failed, so no pair was dropped by it. The README sentence
that lines 1066 and 3760 are "written as the sources spell them, without a ZWJ" was wrong; the section "Spellings KE2 may meet" below now says what is there.

**Counts.** Kept pairs 5,987 → 5,958 (person 1,790 → 1,767, place 661 → 655; org, event and name_word unchanged);
`not_a_place` 833 → 857; `crime_person_wd` 0 → 34; no other check changed. The CSV has 11,916 rows (11,974 at `1936a2d6`) and the drop log 2,042 rows (2,013 before).

The new answers are cached in `wikidata-cache-2026-12-02` (in `sourav-dhar`'s data folder, with the other caches): 20 query answers
(`person_*.json`, `closure_*.json`, from QLever, 200 ids per query) and 60 label answers (`labels_*.json`, from `https://www.wikidata.org/w/api.php`
`action=wbgetentities`, 50 ids each); with the three cache folders the build is byte exact. sha256 of each:

| File | sha256 |
|---|---|
| `person_2cbbb7e48d96.json` | `eb66445b7c1fa128f900de457424157ff22174c140a4eb299cbc283d815ccd55` |
| `person_625608a0eafc.json` | `f83216e83e29a5d4ec3af6ff1cc7a955bd4d7ba362e258584d1604a3d33d7674` |
| `person_8276ec298492.json` | `41de8446c356e0ddc277d7cf838c88663b15c0d4e3af802d0fe95bc6df6535bc` |
| `person_4be6ad24af68.json` | `6decb8b941000c9c01035e8cd1c765212a36a9e07bce649f8dd31236e26500c7` |
| `person_a1394bf1a9b1.json` | `89e2e3245c1bc0b6084e64b3e63386839ff6b2c9f6f31092a0d039a279d1d49d` |
| `person_749d588211e7.json` | `97666e70a5069980267029982cf7190fb7e66e3f576ae0c5f5364ad9a8349bcd` |
| `person_9bc063b15cd5.json` | `bae60bf77a824aa48b39298f45e0ab21f658e43ed7171e4013081d0827c36e98` |
| `person_dacf626ad62e.json` | `a8d7b27dcad77791f03220add9173d272e703d0669f4487d58c43bb94f5d3b50` |
| `person_53f43ffc2899.json` | `0e7f21f4baa8b7325458ff4a88bd643427f407679f5fdca78fac2dc3b1dd7d29` |
| `person_1ff19a7c6554.json` | `7b367c7bfcbe75f0dab5668b61979bf2ca53777868fb85f67569fed53f4a521a` |
| `closure_e64adb58bd6c.json` | `2b63077506c923503b16b38cfd21bcf81c316ade62e2ad184e467c557379a15f` |
| `closure_7af8155b36d3.json` | `1589bd8368847c76c6be8f2a4ac2008b80f842555a331d65ff94de7e916b8fae` |
| `closure_97c3a18a1513.json` | `21ff7bdcfdc05749e5b2b1ccf235281a65619e16350a6696a0036cd1f854b05c` |
| `closure_297408ac8171.json` | `df9e42aa809737c834e8e6d4077ebee61d45ada40a9b99c3eab57a7f356c732f` |
| `closure_867f4a94d92f.json` | `4fa193cd3cfbe1b4b35f7864f6d0962c909cc29695e08bd64a1ff54424583803` |
| `closure_9d5b70418766.json` | `ce3129628388d4624aa82671dd17f86cea87927c26f5c0c25568f6f6173467d7` |
| `closure_e54cc40d69fc.json` | `26e288f3ecc55af463c12565444b9c0315ddbcfe8b777f3bb03bf650360f1e6a` |
| `closure_369af4927cba.json` | `a681c6a8f179adb34a9e8bf81070dd958da722382a5e5c47f25e56d3e55f0343` |
| `closure_33a4cdf3c12f.json` | `d865962e14980a6ac6f7bc0439df9f37babda4783303c3ac85a24c610b7e1643` |
| `closure_174286ed4807.json` | `be78c33fddae53161dccc83322011569ab4c0ba4fd189d186ae431b4430eafd9` |
| `labels_774b991f7f86.json` | `87aa43c7612efe3282fbbe5ce0f9182229261e1037ac30283712598d00df2930` |
| `labels_335fd4781608.json` | `bd299cccb0dbbc44a09f62b020a1ad943e8889936bfd7a02f1e64e4fb15be760` |
| `labels_628e0dc23c14.json` | `e226a2366f089a32025e78e83b8045f7b50024674c21903e5e0499720b845111` |
| `labels_04f2582bb758.json` | `bac73d44cb0b88275580d20ad84bfffb3b8ff9ff78df335664b7b69d04358c8d` |
| `labels_badf7284d8c5.json` | `6f6c1ddf767a483cf5fb6fb4bb500dabd545e8f642b6d5931eaababc5eb8e0fe` |
| `labels_407329892c0a.json` | `a4826360731759653759d3ea8df091b405f2127be0f3a595370ed85e2baf7110` |
| `labels_c302c689cd6b.json` | `de2266aad6f367e0cfcde39ba378fc1ff1d7c50def7005e03abb8a5f3fe7dc1e` |
| `labels_b2b64d9f8469.json` | `2c3f53e554c9782995400f5b4ac1c5938001a630ab79bd9ab122c666539ea201` |
| `labels_9aeb28f1ca20.json` | `8ecae741104aa6c1ed9ef5da8e4f652f6700ea7aa9ccf0f7872bfbb1fd253d30` |
| `labels_8bb156dba117.json` | `1ee1f42364ae41f58a469b0d764174e7886d2b351794be373bcd372b5ae9620a` |
| `labels_9b8b1ae58360.json` | `2665b529d928521fc32f752c0563a6e333189377ccb5fce7d8bd53753daeaf06` |
| `labels_8e6caed0532f.json` | `11f78a821a02bb15397aa09fdede230f13fedb11a7382d43151f0fd1fecce55b` |
| `labels_1e1244338385.json` | `119cd2b44d84cba450dc3665d9fd3b5bab2e9ee7202efbb900693c36ef6b0de1` |
| `labels_ea65f6629a00.json` | `fecea6f703e94e9983cca2945c7615143a6a33af06ead449f855ebfe3f81bdd1` |
| `labels_0700a6122442.json` | `790c1134d12c08a51ecc35a52c61b264a51a68040cb7bba0494172aebfcbd070` |
| `labels_8cf77551fbde.json` | `c9d38a1f3c42336db1cc3c0aa27e4569d68ef04c4829d4336953d87f031bf050` |
| `labels_6398550798a2.json` | `9abf03e5e18071a1898751129d37cd8580688d0444f70ff23982f706b17c4172` |
| `labels_51e0e700a918.json` | `37f398207dc8ffdd3cd3d8b5757af752f85371915cb93a6d38fe442101c4b2d6` |
| `labels_b5cabdcbd3a8.json` | `0006132d6f9cf763287008ad138ca860424e58b4b546e5c48118186cb7ef2625` |
| `labels_a8e7430f9932.json` | `570198696c94785f612fc2fd0e8a05016d2818f09b90315333082cdc04560f41` |
| `labels_06cc209807f0.json` | `d9516c9b957b32beef0a5421ceeae136092df2cb9946b0021889c2cdd29bcbee` |
| `labels_56e04bc944e8.json` | `f04b20fa526b35e550e8f31f909ac67a9110d4b0c5460454c5c26b458f7e5d44` |
| `labels_46212d9fa5b5.json` | `b2c40a23cd11e7f7d37439ed2a619a0165a95b453a1ebdf1acaebbb40aebe21f` |
| `labels_615215ca5bef.json` | `c92bddf97b7090e6f1f414f78dee6f0fbfa98e5e3143c9b1be78eaa87896098b` |
| `labels_01d3a9f97610.json` | `2071c23c3e0c1f52927f8a47c52d1ea916672df4e6c9f3bf4c70b81b3042f465` |
| `labels_ec7541fccde4.json` | `fe7523c89d994136ebff53fe83013504441da6364b3c2e0c4df512ce90ffff05` |
| `labels_852f2c15ecd1.json` | `c48b3fdb1939a6244a36aa1c38a6bc2945f8a65b66fd19a0333da63ff5714f39` |
| `labels_5c858208543e.json` | `1918a98fbbe6d8bfdaf74636baf8be7e293776d1daeb9e071f0a1d1154629ee2` |
| `labels_75c2f6bb3ea8.json` | `fa6966d164243268f40fa1341a981b6e5aa16abb6aef4ad1dd36a11840738682` |
| `labels_d0db41dea45c.json` | `d6a2700f64624e2d4b4f1f6384444e999b0a606c7bc27e25b55f3211e9991c44` |
| `labels_ab363acb22f4.json` | `2cb879a0d23748ce5b35f6f1694911c22e20375befdd4b62e4b8e17e147f3d22` |
| `labels_3cbcf959b710.json` | `65b4e6ae45c73f53e852948eef9a454a83794f3f5062032eb8fa3acd02ca3b05` |
| `labels_9b63fcb25b7f.json` | `65a14fac640515b2297a3722726b57273f722174ec4e05bd5a5adec2178faefc` |
| `labels_cc9b8e2cbdb7.json` | `a6cfc97dac905420491b79b29c4c67b4d314fc855576b187a4bc0fa4612e697b` |
| `labels_d0c5d1df11bc.json` | `6887baf7b5ea8c9fe6bbf33e0ec054a72440625de32cb58e5f056bba32addd61` |
| `labels_f25be57f532e.json` | `026044fc0848e60fe99d6b49eed6c2f3bc80c324587b3f503f774e080861ba52` |
| `labels_acef32d2ec7a.json` | `ac48dde177ccca4371f9e25ba1f0b182e4e512148327b741899faac38b1b1854` |
| `labels_a81eafcda2fa.json` | `34105c9ccbd48158ffc45821f6d0182a5165fed522f77a3ff60d3fb2710f008e` |
| `labels_8105d7e5489f.json` | `983f33747e1ca70fddd7acfb1810b65b2a486c06f6f9883a7617ac82af12361f` |
| `labels_059988c6332e.json` | `f056a7a94aa60cf2a95dbdeb6d04815c679682ab6091702d37f6e70100dafe3d` |
| `labels_f82c824cf237.json` | `3323e445b419d16e91fc2f953db42ae7e7941bece5a0bc820b11eb428f987f3f` |
| `labels_dfa426b0645c.json` | `2367bae7fdab4a965d0e3ec84f163f1a1f41e3fcbb6f621be0154c9b0fd0a331` |
| `labels_a49676872f1e.json` | `76bbf957dd39efbab583d616cd6410283c05f3bba193e04f7c27ba234bc37e1a` |
| `labels_79c69c68fe91.json` | `33d6d6a76a7b54bbe181407706e4a095a4056f3cb1b775737a5606ce1b89dde5` |
| `labels_144f4e7e515b.json` | `68da9c3c41e5eed744024a9b301335ed71c699ce94674d5c32b68e2f7ad3d3cc` |
| `labels_3cbd77a0b088.json` | `9ae6c43443e7637b9d4af7376c174b53ccb47eb38378e15d28b6e27be5757940` |
| `labels_56588c7f894f.json` | `d3db363b6b8bd1fe26995cc2278b8ffebfe2e97a2c9349848af927e95f151928` |
| `labels_88c484ec05b0.json` | `5b36cfe1720f40d01daaf1e13eeada1241287fbdd9fc6c277c4931cd43f0beb3` |
| `labels_082e07608951.json` | `fc5e001c5e8c5eeb35960882b09c0b28889039d4e8859de9acf358559a538d2c` |
| `labels_e5dfdc62508e.json` | `420d782619ac609e3df7c7579478ec96c45d669846cf37a7a3d5103a2087f43b` |
| `labels_d8609db4e6b6.json` | `02c299ddae44145b26f6aa3b13367a856deb72462942c25f14da97357a7b5b8f` |
| `labels_27284df96ff2.json` | `67bdde953a03792c507fd750900b2785d7b8c5e8f86ded717c95117511f62cbd` |
| `labels_307dfa48ef76.json` | `be1f48a8b6dbaace4a265fae3a39b8d03eede2f115035581c3416a58aa760ebc` |
| `labels_98a37e8be5f4.json` | `6e7dd40a297aee100b4c3d518f1c3c065daeb294456569f39d44115bbc521f4a` |
| `labels_ddb8be8b9493.json` | `b9717bb2bc99b5a75e14d252a30c527723ad29d739d9625cf6f883a3d7375d45` |
| `labels_5fb3173d8afc.json` | `c26e19251ee3758578d2d4b051d419c3c11b890f4d33d030a762602095cfeb7c` |
| `labels_d832343045c5.json` | `be6f5401f4ade85c12fcf70fc331deb3c42e70701509727f4ed402c45dda0adb` |
| `labels_ee4427fbcc12.json` | `93858729ac115e81b6db17da961ff27bec626c0a1606744359fee65636448a2e` |
| `labels_944c374f82a9.json` | `09efc0d1c67890730452321e5a9f02105ab0d235862f6b6768b3f472ce8d1fb7` |
| `labels_3100f3ea1bcd.json` | `020e4b3345647d279bd980bbba798a4ebfdfaf6b937c10f439c73f28930b28dc` |

## Events typed `place`

Shankar's review pointed at about 20 wars and battles and 3 attacks among the place rows (lines 5533, 7135, 7423 of the f60fdc9 file).
Those rows, and the other occurrences among the sampled place entities, are `type = event`; in this version 3 of the 53 are kept (the rest are translated words, fail the alignment check or are crimes). The retag is applied
after the sampling, so no name, id or row order changes (`type` is the only column that changes on these 106 rows).
Rule: has coordinates and a bn.wikipedia article, is not a person, and `wdt:P31/wdt:P279* wd:Q1190554` (occurrence),
minus items that are also an architectural structure, building, rapid transit (system or line), bazaar, town
panchayat, proposed tower, art movement or museum (`NOT_EVENT`). The plain occurrence rule alone also returned metro
systems, mosques, mausoleums and a tower (Wikidata's class tree puts them under "process"), 84 of the 2,000 sampled
place entities; with the exclusions it returns 53 (a plain check of the 53 labels: wars, battles, sieges, massacres,
assassinations, festivals, fairs, tournaments, an agreement). Only sampled `place` rows are retagged; the one org
that the query also returns (a university) stays `org`.

The query is `event_query()` in the script; it runs on QLever's copy of Wikidata (`https://qlever.dev/api/wikidata`),
is cached like the other 25 answers (`event_Q1190554.json`, sha256 in `ke2_names_bn_v1.json`) and returned 1,329
items, 53 of them among the sampled place entities. Counts after the retag, before the checks: place 1,947, event 53, org 1,000, person
2,000; after the checks: place 655, event 3, org 542, person 1,767. The three attacks (lines 5533, 7135, 7423 of the f60fdc9 file) are dropped as translated words and crime events. The occurrence query
answers as QLever's copy stood on 29 Nov; the other 25 answers are WDQS answers of 28 Nov.

## Personal data

`person` rows are people who have a Bengali Wikipedia article (and a Bengali and an English Wikidata label). The file
holds names, Wikidata Q-ids and sitelink counts only: no birth dates, no addresses, no other attribute of a person, except the `region` column: for a person it is derived from the Wikidata citizenship (P27), `in_bd` or `other` (for a place or an organisation it comes from the country, P17, or P27).
Everything comes from public Wikidata, CC0. Aksharantar `name_word` rows are words (often a surname or a first name),
not people.

## Spellings KE2 may meet

Three word-initial র্য forms (lines 1032 and 3714, two Wikidata labels, and line 10660, the Aksharantar word র্যুবের্গ). The two Wikidata labels carry the joiner that Wikidata's own label has: a ZWNJ in র‌্যালি (U+09B0 U+200C U+09CD U+09AF …) and a ZWJ in র‍্যান্ডলফ (U+09B0 U+200D U+09CD U+09AF …; the third word of a person's name). They were written without it in the earlier pushes, and the old text here said that the sources spell them that way; that was wrong (see "Changes after the 2 Dec reviews"). The Aksharantar word has no joiner in its source and is kept as it is. Altogether 14 Bengali labels carry a U+200C or U+200D (lines 108, 194, 308, 1032, 1686, 1788, 2894, 2970, 3672, 3698, 3714, 4898, 4900, 5432). NFC only, never NFKC; ZWJ and ZWNJ are kept, and the hygiene check allows both.

## Read before use

- **The English label is the entity's English name, not always a spelling of the Bengali form.** The checks of this version
  drop the pairs where it visibly is not (an added, missing, swapped or translated word, a title, a description after a comma),
  so the kept pairs lean to names written word for word; they are not a verified set of spelling pairs. A kept `person` pair can still carry
  a different transliteration of one word, and a Bengali reader's check of the place, org and event rows is still needed.
- **The kept sample leans to short names.** The alignment check drops long names, titles and initials more often than short ones, and
  the `org` and `event` types lose the most (458 of 1,000 orgs and 50 of 53 events are dropped; 542 and 3 are kept).
  The sample is no longer half `in_bd` per type.
- **`place` is screened by Wikidata class.** Places whose P31 class is a station, museum, building, road, dam, school, college, language and so on
  are dropped (`not_a_place`); what is kept are items whose classes are places (cities, villages, union councils, upazilas, rivers, mountains, historical states and countries, ...). A class that is in no list (a lander, a trademark, a hotel) does not make a place, and stadiums, grounds and
  arenas are structures; the gate is described under "The place gate". Religious buildings (mosques, temples, churches, shrines, tombs and the like) are structures and are dropped; a holy city, a sacred place and a pilgrimage site, which are no buildings, stay places.
- 48 Bengali forms occur more than once (49 extra rows): 46 are one Bengali word with two Latin spellings in
  Aksharantar, and the rest are two entities with the same Bengali label or a word pair that is also an entity's label (pairs with the same
  Bengali and Latin forms: the first is kept, the later one is dropped as `duplicate`).
- **Wikidata changes daily.** The query answers used here are kept outside the repo (in `sourav-dhar`'s data folder): the 26 sampling answers of 28 Nov
  (25 from Wikidata, 1 from QLever, about 60 MB, sha256 of each in `ke2_names_bn_v1.json`) the 25 P31/description answers of 30 Nov and the 80 answers of 2 Dec (P1196/P1399/P157, structure closure, wbgetentities labels) (about 1.8 MB, listed above). With those answers
  the script rebuilds this file byte for byte; a fresh query gives a newer snapshot with different rows. The CSV is the deliverable.
- `count_bn_sample` word rule: the split regex of `word_cost.py` in #923 (whitespace, Unicode punctuation and
  symbols; ZWJ/ZWNJ kept), after NFC. Whole words only: কলকাতার does not count as কলকাতা. A multi-word name also
  matches across punctuation (এম এ মান্নান matches এম. এ. মান্নান).

## Commands

```bash
cd teams/02-data-b/mix
# inputs: Aksharantar ben.zip at the pinned revision, and the two bn raw parts of sample v0
hf download ai4bharat/Aksharantar ben.zip --repo-type dataset \
    --revision e418c1fc928d9f5393af33268472cf20c1891be8 --local-dir dl_aksharantar
python ke2_names_bn.py --cache <wikidata-cache-2026-11-28> --screen-cache <wikidata-cache-2026-11-30> \
    --review-cache <wikidata-cache-2026-12-02> --aksharantar-zip dl_aksharantar/ben.zip \
    --bn-parts <raw>/train/ind-bn-fw2/part-00000.parquet <raw>/train/ind-bn-sangraha-v/part-00000.parquet \
    --out ke2_names_bn_v1.csv --dropped ke2_names_bn_v1_dropped.csv --summary ke2_names_bn_v1.json
python ke2_names_bn_checks.py ke2_names_bn_v1.csv <wikidata-cache-2026-11-30> <wikidata-cache-2026-12-02>   # the ported validator on the CSV: 0 in every check, exit 0
python -m unittest test_ke2_names_bn        # 112 tests; made-up data and the committed files, no network
# F2: one doc per row (doc_id <row>:<id>:<script>, text = name), and the whole CSV as one doc, then Team 1's runner
mkdir -p f2_in
python -I -c "import csv,pyarrow as pa,pyarrow.parquet as pq; r=list(csv.DictReader(open('ke2_names_bn_v1.csv',encoding='utf-8'))); \
pq.write_table(pa.table({'doc_id':[f\"{i}:{x['id']}:{x['script']}\" for i,x in enumerate(r)],'text':[x['name'] for x in r]}),'f2_in/rows.parquet'); \
pq.write_table(pa.table({'doc_id':['ke2_names_bn_v1.csv'],'text':[open('ke2_names_bn_v1.csv',encoding='utf-8').read()]}),'f2_in/whole_file.parquet')"
python -I ../../01-data-a/spec_v1/run_f2.py --inputs f2_in --out f2_out
```

An empty `--cache` folder makes the script query Wikidata (about 4 minutes: 25 queries, 1 to 37 s each, plus the event
query on QLever, about 3 s), and an empty `--screen-cache` folder makes it run the 25 P31/description queries on QLever (about 4 minutes, 200 ids each); with the saved answers the build takes about 10 seconds (8 to 12 s; the word alignment is most of it) and is deterministic (two
builds give the same bytes). The raw parts are `ind-bn-fw2` sha256 `fda2605f…` (11,205 docs) and
`ind-bn-sangraha-v` sha256 `84a59d86…` (10,328 docs).

## Checks

An independent recheck (its own code, not this script's) found one bug, fixed in this version: a name that ends a
document was counted more than once. After the fix, `count_bn_sample` was recounted for all 8,000 Bengali forms
(0 differences) and, with a separate regex method, for a seeded 150 (0 differences). Rerun on the f60fdc9 file, the
recheck's row checks match all 3,000 Aksharantar pairs to the zip (source Wikidata, right split) and 4,998 of the
5,000 Wikidata entities to the saved answers; the other 2 differ only by the filter fixes above (a double space
collapsed in one English label, and Ḥabīb al-Raḥmān al-Aʻẓamī kept under the ʻ ʼ rule).

**Article check (29 Nov).** All 5,000 Wikidata entity ids in the file were looked up in QLever's copy of Wikidata
(live, `https://qlever.dev/api/wikidata`, one query with the 5,000 ids in `VALUES`): **5,000 of 5,000 have a
bn.wikipedia.org sitelink, 0 missing** (run on the CSV of 29 Nov; the 2,967 ids kept in this version are a subset of those 5,000, and the 5,000 sampled ids are the same).
The Aksharantar pairs (words, not entities) are outside this rule. The query (the ids come from the `id` column of the
CSV of 29 Nov, the rows that start with `Q`):

```sparql
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX schema: <http://schema.org/>
SELECT ?item (COUNT(?a) AS ?n) WHERE { VALUES ?item { wd:Q692 wd:Q48249 ... 5,000 ids ... }
 ?a schema:about ?item; schema:isPartOf <https://bn.wikipedia.org/>. } GROUP BY ?item
```

```bash
python -I - <<'PY'
import csv, json, urllib.request, urllib.parse
rows = list(csv.DictReader(open("ke2_names_bn_v1.csv", encoding="utf-8")))
ids = sorted({r["id"] for r in rows if r["id"].startswith("Q")})
query = f"""PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX schema: <http://schema.org/>
SELECT ?item (COUNT(?a) AS ?n) WHERE {{ VALUES ?item {{ {" ".join("wd:" + q for q in ids)} }}
 ?a schema:about ?item; schema:isPartOf <https://bn.wikipedia.org/>. }} GROUP BY ?item"""
req = urllib.request.Request("https://qlever.dev/api/wikidata", data=urllib.parse.urlencode({"query": query}).encode(),
    headers={"User-Agent": "era-v5-lab-data-b/0.1 (course project; python urllib)", "Accept": "application/sparql-results+json"})
have = {b["item"]["value"].rsplit("/", 1)[1] for b in json.load(urllib.request.urlopen(req, timeout=300))["results"]["bindings"]}
print("entities", len(ids), "with a bn.wikipedia sitelink", len(have), "missing", len([q for q in ids if q not in have]))
PY
# entities 5000 with a bn.wikipedia sitelink 5000 missing 0
```

**Build output (last line of `ke2_names_bn.py`, the JSON summary; the full summary with the input hashes is
`ke2_names_bn_v1.json`).**

```json
{"rows": 11916, "bytes": 1077587, "sha256": "60d56f4a858ae6322aa1509f590a5bd72066f5ed5f0e8a9f85d582d2aea31d49", "pool_entities": {"person": 61524, "org": 7502, "place": 29274}, "wikidata_dropped_by_filters": {"bengali label": 4266, "english label": 171}, "pool_in_bd": {"person": 21960, "org": 2445, "place": 16509}, "picked_entities": {"person": 2000, "place": 2000, "org": 1000}, "picked_in_bd": {"person": 1000, "place": 1000, "org": 500}, "aksharantar_pairs": {"pool": 18596, "picked": 3000}, "bengali_forms_seen_in_sample": 1599, "bengali_forms_unseen_in_sample": 4359, "pairs_before_checks": {"event": 53, "name_word": 3000, "org": 1000, "person": 2000, "place": 1947}, "pairs_kept": {"event": 3, "name_word": 2991, "org": 542, "person": 1767, "place": 655}, "pairs_dropped": {"event": 50, "name_word": 9, "org": 458, "person": 233, "place": 1292}, "failed_checks_pairs_by_type": {"translated_word": {"event": 47, "org": 234, "place": 588}, "not_word_aligned": {"event": 50, "name_word": 2, "org": 435, "person": 186, "place": 876}, "hygiene": {"event": 3, "org": 60, "person": 25, "place": 126}, "length_ratio": {"event": 1, "name_word": 7, "org": 30, "person": 23, "place": 72}, "person_of_text": {"person": 9}, "regnal_number": {"event": 4, "person": 10, "place": 4}, "duplicate": {"person": 1}, "not_a_place": {"place": 857}, "crime_event": {"event": 16}, "crime_person": {"person": 15}, "crime_person_wd": {"person": 34}, "crime_org": {"org": 1}, "crime_words": {"event": 14, "org": 1}, "tsai_review_2dec": {}}, "not_a_place_by_kind_pairs": {"education": 100, "geography_of": 10, "language": 13, "no_p31": 14, "organisation_or_other": 73, "power_plant": 3, "rapid_transit": 11, "religious_building": 175, "restaurant_shopping_brothel": 22, "structure": 366, "structure_via_subclass": 70}, "hygiene_kinds_pairs": {"apostrophe": 22, "comma": 141, "latin ampersand": 19, "latin comma": 74, "latin dash": 7, "latin non-Latin character": 108, "non-Bengali character": 168}, "latin_is_spelling_false_pairs_before_checks": {"event": 47, "org": 234, "place": 588}, "tsai_review_2dec": {"caught_by_rules": ["Q11903", "Q14356", "Q19878", "Q24334", "Q53620", "Q57675", "Q149136", "Q189147", "Q299574", "Q315214", "Q343327", "Q587593", "Q958334", "Q1112971", "Q1322445", "Q4666114", "Q4840673", "Q5232144", "Q6917688", "Q6943009", "Q7631759", "Q18126443", "Q18988084", "Q20824334", "Q31725950", "Q60771890", "Q66602007", "Q86913668"], "only_by_fallback_list": []}, "joiner_labels": {"bn": {"joiner": 14, "missing": 0, "other": 0, "same": 2953}, "en": {"joiner": 0, "missing": 0, "other": 1, "same": 2966}, "missing_ids": [], "changed_ids": ["Q16394", "Q34713", "Q41087", "Q103844", "Q171764", "Q173180", "Q203460", "Q319196", "Q5243751", "Q7564527", "Q13059204", "Q16078948", "Q70164032", "Q85852314"], "changed_rows": [["Q16394", "bn"], ["Q34713", "bn"], ["Q41087", "bn"], ["Q103844", "bn"], ["Q171764", "bn"], ["Q173180", "bn"], ["Q203460", "bn"], ["Q319196", "bn"], ["Q5243751", "bn"], ["Q7564527", "bn"], ["Q13059204", "bn"], ["Q16078948", "bn"], ["Q70164032", "bn"], ["Q85852314", "bn"]], "other_difference_ids": [["Q18559626", "en"]], "failed_after_restore": {}}, "dropped_log": {"file": "ke2_names_bn_v1_dropped.csv", "rows": 2042, "sha256": "b172ce0a1dfb73fab7447f47da93d19f4aad1e2266b7bf2786584937a6f6502b"}, "seed": 20261129}
```

**Kept rows against the f60fdc9 file (2 Dec).** Every one of the 11,916 rows of this file is byte-identical to the same row of the f60fdc9 file (checked line by line), in the same order, except the 14 Bengali labels that are restored from Wikidata's own labels (name) and 1 recounted `count_bn_sample` value (Q41087: 138 to 0, because the corpus writes that word without the ZWNJ, so the form with it does not occur). Nothing else was edited; rows were only removed.

**Events and the licence column (first push):** the name columns are byte-identical to the first push of the CSV (all 16,000
`name` values and every column except `type`, `licence` and the new `latin_is_spelling`; changed cells: `type` 106 (the 53
events, two rows each), `licence` 6,000, checked by a column-by-column comparison with the first push at `a354d276`).

**F2 (3 Dec, rerun on this CSV).** Team 1's `spec_v1/run_f2.py` (sha256 `1651b372…`, unchanged) with G9's fingerprint set v2 (set_sha256
`2826a3b8…`), run on this CSV (sha256 `60d56f4a…`) two ways: one document per row (11,916 docs, text = the name) and the whole
file as one document, with the commands above (inputs `f2_in/rows.parquet` sha256 `f752c5af…`, `f2_in/whole_file.parquet` sha256 `09b5d678…`). **0 flagged in both, 0 errors**
(`ke2_names_bn_v1_f2.json`; the run took about 3 s, so the 15-minute limit was not near). A positive control (a document holding the lab canary, next to a plain one) was dropped
as expected again, so the check was live. F2 matches runs of 13 words, and no name here has 13 words (the longest has 9), so the per-row run can only find a canary string; the whole-file run covers
runs across rows. Earlier runs, for the record: on the first push (`a354d276`, 16,000 rows, sha256 `1f062843…`) on 29 Nov, 0 flagged; not rerun on the f60fdc9 file (`cbd0cb76…`); on 30 Nov at `1936a2d6` (sha256 `eea17297…`), 0 flagged (kept under `earlier_runs` in the json). The names in this file are a subset of the names in
those 16,000 rows; the rerun above is what stands for this CSV.

## Not covered here

- R6 (misspellings, wrong/right pairs) comes in a **separate PR** (`ke2_misspell_bn_v1.csv`); it is not part of this
  one. `bn_word_sheets.py` here mines the candidates from the same two packs (one common Bengali spelling confusion
  apart, the wrong form at most a tenth as common); a Bengali reader checks the marks, and the file will hold the
  pairs marked as misspellings and, as a separate `kind`, the pairs marked as real-word confusions (both forms are
  real words), the way #1013 tags them.
