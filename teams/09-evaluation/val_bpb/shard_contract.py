"""One shard contract for the evaluation readers (V6-PA-002).

val_bpb.py and harness_lab/verify_bpb_scorer.py both read Team 1's shards. Both used to take every *.json under a folder that looked
like a manifest. A folder that holds a retried attempt, a stale copy or a stray manifest then scored the wrong shards, and nothing
bound the shards to the tokenizer, dictionary, encoder or end-of-text id the model was trained with. This module is the one place
that decides which manifests are scored and what each must be bound to. Both readers call it before they build any window.

Three ways to name the shard set, in this order:
  committed  the folder is a synced store (it has done/): only the outputs the done markers list, through Team 1's strict resolver.
  pinned     --manifest-list FILE: a JSON list of {"path": ..., "sha256": ...}; every file must exist and match.
  flat       any other folder. Refused unless the caller passes allow_flat (test packs); the result then says "flat".
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parents[1] / "01-data-a" / "pipeline"
SHA_SLOTS = slice(3, 11)  # header slots 3-10: the tokenizer or dictionary sha256 (verify_shards.SHA_SLOTS)
SHARD_MAGIC, SHARD_VERSION, SHARD_HEADER = 20261025, 2, 1024


class ShardContractError(ValueError):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_manifest(name: str) -> bool:
    return name.endswith(".json") and not name.startswith("._") and not name.endswith((".quality.json", ".quality_report.json"))


def _read(p: Path):
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return j if isinstance(j, dict) and "payload_uri" in j and "shard_id" in j else None


class Catalog:
    """The manifests to score: [(path, manifest dict)], how they were chosen, and one digest of the chosen set (a canonical form: the authority, then every
    manifest's shard id and sha256 in order)."""

    def __init__(self, items, mode: str):
        ids = [j.get("shard_id") for _, j in items]
        paths = [str(p.resolve()) for p, _ in items]
        if len(set(paths)) != len(paths) or len(set(ids)) != len(ids):
            raise ShardContractError("the shard set names the same manifest or shard id twice")
        self.items, self.mode = items, mode
        canon = [mode] + [f"{j.get('shard_id')} {_sha(p)}" for p, j in items]
        self.digest = hashlib.sha256("\n".join(canon).encode("utf-8")).hexdigest()

    def identity(self) -> dict:
        return {"selection": self.mode, "catalog_sha256": self.digest, "manifests": len(self.items)}


def _committed(folder: Path, split):
    sys.path.insert(0, str(PIPELINE))
    try:
        import store_layout
        paths = store_layout.committed_manifests(folder, store_layout.is_shard_manifest)
    except store_layout.StoreLayoutError as e:
        raise ShardContractError(f"the committed store is not consistent: {e}") from e
    finally:
        sys.path.remove(str(PIPELINE))
    items = [(p, j) for p in paths if (j := _read(p)) is not None and (split is None or j.get("split") == split)]
    if not items:
        raise ShardContractError(f"the committed store lists no {split} shard")
    return items


def _pinned(folder: Path, manifest_list, split):
    listed = json.loads(Path(manifest_list).read_text(encoding="utf-8"))
    items = []
    for row in listed:
        p = Path(row["path"])
        p = p if p.is_absolute() else folder / p
        if not p.is_file():
            raise ShardContractError(f"manifest list names {row['path']}, which is not a file")
        if _sha(p) != row.get("sha256"):
            raise ShardContractError(f"{p.name} differs from the sha256 the manifest list pins")
        j = _read(p)
        if j is None:
            raise ShardContractError(f"{p.name} is not a shard manifest")
        if split is None or j.get("split") == split:
            items.append((p, j))
    if not items:
        raise ShardContractError(f"the manifest list names no {split} shard")
    return sorted(items)


def discover(folder, split: str | None = "validation", manifest_list=None, allow_flat: bool = False) -> Catalog:
    """A root with done/ is a committed store and is validated first. A manifest list over it must be a duplicate-free SUBSET of the committed set
    (same files, same hashes). A folder with no done/ takes a pinned list as an offline export, or a flat scan only with allow_flat."""
    folder = Path(folder)
    if (folder / "done").is_dir():
        committed = _committed(folder, split)
        if manifest_list is None:
            return Catalog(committed, "committed")
        pinned = _pinned(folder, manifest_list, split)
        known = {str(p.resolve()): _sha(p) for p, _ in committed}
        for p, _ in pinned:
            if known.get(str(p.resolve())) != _sha(p):
                raise ShardContractError(f"{p.name} is pinned but is not in the committed set of {folder.name}: a manifest list may only choose among committed manifests")
        return Catalog(pinned, "committed-subset")
    if manifest_list is not None:
        return Catalog(_pinned(folder, manifest_list, split), "pinned")
    if not allow_flat:
        raise ShardContractError(f"{folder} is a flat folder: give a synced store (with done/) or --manifest-list, "
                                 f"or --allow-flat-shards for a test pack")
    items = []
    for p in sorted(folder.rglob("*.json")):
        if "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        j = _read(p)
        if j is not None and (split is None or j.get("split") == split):
            items.append((p, j))
    return Catalog(items, "flat")


class Profile:
    """The immutable selected profile a shard set is scored against (V7-PA-002): built from the run and its validated assets, never from the manifests.
    native: the shards are native dictionary shards, so the dictionary AND the encoder sha256 are both required. A profile that is not native refuses a
    manifest that declares a dictionary. eos_id and vocab come from the loaded artifacts. fixture=True labels a test pack: header stamp and EOS may be absent.
    shard_tokenizer_sha (native only): the tokenizer_sha256 the shards' manifests record, when it is not the loaded tokenizer.json. Team 1's writer in
    dictionary mode records the dictionary's own tokenizer_p1536.json there (shard_writer.py), while the scorers load the dictionary's tokenizer.json
    (the plain byte table's 1,202,479 strings), so the two differ on every real indic3 shard. Not given: the loaded tokenizer.json, as before.
    It comes from --shard-tokenizer-sha256, or from the eval profile's shard_tokenizer_sha256 (make-profile --shard-tokenizer-sha)."""

    def __init__(self, tokenizer_sha, eos_id=None, vocab=None, dictionary_sha=None, encoder_sha=None, fixture=False, shard_tokenizer_sha=None):
        if (dictionary_sha is None) != (encoder_sha is None):
            raise ShardContractError("a native profile needs the dictionary sha256 and the encoder sha256 together")
        if shard_tokenizer_sha is not None and dictionary_sha is None:
            raise ShardContractError("the shards' own tokenizer sha256 is for native dictionary shards: give it with the dictionary and encoder sha256")
        if eos_id is None and not fixture:
            raise ShardContractError("the selected profile has no EOS id: pass the loaded artifacts' eos_id (or label the run a fixture)")
        self.tokenizer_sha, self.eos_id, self.vocab = tokenizer_sha, eos_id, vocab
        self.dictionary_sha, self.encoder_sha, self.fixture = dictionary_sha, encoder_sha, bool(fixture)
        self.native = dictionary_sha is not None
        self.shard_tokenizer_sha = shard_tokenizer_sha

    def identity(self) -> dict:
        d = {"native": self.native, "tokenizer_sha256": self.tokenizer_sha, "dictionary_sha256": self.dictionary_sha, "encoder_sha256": self.encoder_sha,
             "eos_id": self.eos_id, "valid_vocab": self.vocab, "fixture": self.fixture}
        if self.shard_tokenizer_sha is not None:   # only when given, so every other profile keeps its profile_sha256
            d["shard_tokenizer_sha256"] = self.shard_tokenizer_sha
        return {**d, "profile_sha256": hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()}


def check_binding(name: str, j: dict, head, profile: Profile) -> None:
    """Raise ShardContractError unless the manifest and the .bin header are bound to the selected profile. head: the header as an int32 array (3 counts, then
    the sha slots)."""
    import numpy as np
    if (int(head[0]), int(head[1]), int(head[2])) != (SHARD_MAGIC, SHARD_VERSION, j["token_count"]):
        raise ShardContractError(f"{name}: unexpected .bin header {[int(x) for x in head[:3]]}")
    shard_tok = profile.shard_tokenizer_sha or profile.tokenizer_sha
    if j.get("tokenizer_sha256") != shard_tok:
        hint = (" (native dictionary shards record the dictionary's tokenizer_p1536.json: give its sha256 as the shards' tokenizer sha256, "
                "--shard-tokenizer-sha256, or the eval profile's shard_tokenizer_sha256)" if profile.native and profile.shard_tokenizer_sha is None else "")
        which = "the shards' tokenizer pinned for this run" if profile.shard_tokenizer_sha else "the one loaded"
        raise ShardContractError(f"{name}: tokenizer {str(j.get('tokenizer_sha256'))[:12]} is not {which} ({str(shard_tok)[:12]}){hint}")
    if profile.native:
        if j.get("dictionary_sha256") != profile.dictionary_sha:
            raise ShardContractError(f"{name}: dictionary {str(j.get('dictionary_sha256'))[:12]} is not the run's {profile.dictionary_sha[:12]}")
        if j.get("encoder_sha256") != profile.encoder_sha:
            raise ShardContractError(f"{name}: encoder {str(j.get('encoder_sha256'))[:12]} is not the run's {profile.encoder_sha[:12]}")
    elif "dictionary_sha256" in j or "encoder_sha256" in j:
        raise ShardContractError(f"{name}: the shard was written with a dictionary and an encoder; the selected profile is not native "
                                 f"(give --dictionary-sha256 and --encoder-sha256)")
    stamp = np.asarray(head[SHA_SLOTS], dtype="<i4")
    stamped = stamp.tobytes().hex() if stamp.any() else None
    want = j.get("dictionary_sha256") if profile.native else j.get("tokenizer_sha256")
    if stamped is None and not profile.fixture:
        raise ShardContractError(f"{name}: the .bin header carries no tokenizer or dictionary stamp")
    if stamped is not None and stamped != want:
        raise ShardContractError(f"{name}: the .bin header stamp {stamped[:12]} differs from the manifest's {str(want)[:12]}")
    eos = j.get("eos_token_id")
    if profile.eos_id is not None and eos != profile.eos_id:
        raise ShardContractError(f"{name}: EOS id {eos} is not the run's {profile.eos_id}")
    if profile.vocab is not None and not (isinstance(eos, int) and not isinstance(eos, bool) and 0 <= eos < profile.vocab):
        raise ShardContractError(f"{name}: EOS id {eos} is outside the vocabulary of {profile.vocab:,} ids")


def check_structure(name: str, j: dict, payload_len: int, idx, docs: dict, vocab=None, tokens=None) -> None:
    """V7-PA-004: the cheap structural checks every consumer runs before it builds a window: format and dtype, the whole payload extent, the index (dtype,
    shape, start 0, end token_count, strictly increasing) and the metadata n_tokens against the index. `tokens` (the uint32 payload) is range-checked
    against the valid vocabulary when given."""
    import numpy as np
    fmt, dt = j.get("format"), j.get("token_dtype")
    if fmt is not None and fmt != "brahmic_u32_v2+doc_index":
        raise ShardContractError(f"{name}: unsupported shard format {fmt!r}")
    if dt is not None and dt != "uint32":
        raise ShardContractError(f"{name}: unsupported token dtype {dt!r}")
    n = int(j["token_count"])
    if payload_len != SHARD_HEADER + 4 * n:
        raise ShardContractError(f"{name}: the payload has {payload_len} bytes; the header and {n:,} uint32 tokens need {SHARD_HEADER + 4 * n}")
    idx = np.asarray(idx)
    if idx.ndim != 1 or idx.dtype.kind not in "iu" or len(idx) != j["doc_count"] + 1:
        raise ShardContractError(f"{name}: the index must be a 1-D integer array of doc_count + 1 entries (dtype {idx.dtype}, shape {idx.shape})")
    if int(idx[0]) != 0 or int(idx[-1]) != n:
        raise ShardContractError(f"{name}: the index runs from {int(idx[0])} to {int(idx[-1])}, not 0 to {n}: some payload tokens are not in any document")
    step = np.diff(idx.astype(np.int64))
    if len(step) and not (step > 0).all():
        raise ShardContractError(f"{name}: the index is not strictly increasing")
    ntok = np.asarray(docs["n_tokens"], dtype=np.int64)
    if len(ntok) != len(step) or not (ntok == step).all():
        raise ShardContractError(f"{name}: the metadata n_tokens differ from the index")
    if tokens is not None and vocab is not None and len(tokens) and int(tokens.max()) >= vocab:
        raise ShardContractError(f"{name}: token id {int(tokens.max())} is not below the table's {vocab:,} rows (the valid vocabulary)")


# ---- V8-PA-002: the selected evaluation profile is linked to the checkpoint ----------------------------------------------------------------------
EVAL_PROFILE_SCHEMA = "eval-profile/1"
HEX64 = re.compile(r"[0-9a-f]{64}")


def _shard_tok_ok(v) -> bool:
    """The optional shard_tokenizer_sha256 field: missing or null, or a 64-character lowercase hex sha256."""
    return v is None or (isinstance(v, str) and HEX64.fullmatch(v) is not None)


def make_eval_profile(checkpoint, run_id, tokenizer_sha, valid_vocab, eos_id, dictionary_sha=None, encoder_sha=None, shard_tokenizer_sha=None) -> dict:
    """The profile a training run (or the lead, for a finished run) pins for evaluation: bound to ONE checkpoint file by its sha256.
    shard_tokenizer_sha (native only, see Profile): the tokenizer_sha256 the run's dictionary shards record, when it is not tokenizer_sha."""
    if (dictionary_sha is None) != (encoder_sha is None):
        raise ShardContractError("a native profile needs the dictionary sha256 and the encoder sha256 together")
    if not _shard_tok_ok(shard_tokenizer_sha):
        raise ShardContractError("the shards' own tokenizer sha256 must be a 64-character hex sha256")
    if shard_tokenizer_sha is not None and dictionary_sha is None:
        raise ShardContractError("the shards' own tokenizer sha256 is for native dictionary shards: give it with the dictionary and encoder sha256")
    return {"schema": EVAL_PROFILE_SCHEMA, "run_id": run_id, "checkpoint_sha256": _sha(Path(checkpoint)), "tokenizer_sha256": tokenizer_sha,
            "valid_vocab": int(valid_vocab), "eos_id": int(eos_id), "native": dictionary_sha is not None, "dictionary_sha256": dictionary_sha, "encoder_sha256": encoder_sha,
            "shard_tokenizer_sha256": shard_tokenizer_sha}


def load_eval_profile(path, checkpoint) -> dict:
    """A pinned eval profile, accepted only for the checkpoint it names: the profile's checkpoint_sha256 must equal the sha256 of the checkpoint file given, and
    its fields must be complete and well formed. A same-shaped checkpoint from another run, or a profile copied from another run, is refused here."""
    try:
        ep = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ShardContractError(f"the eval profile {path} cannot be read: {e}") from e
    need = ("schema", "run_id", "checkpoint_sha256", "tokenizer_sha256", "valid_vocab", "eos_id", "native", "dictionary_sha256", "encoder_sha256")
    if not isinstance(ep, dict) or ep.get("schema") != EVAL_PROFILE_SCHEMA or any(k not in ep for k in need):
        raise ShardContractError(f"{path} is not an {EVAL_PROFILE_SCHEMA} profile (it needs {', '.join(need)})")
    if ep["checkpoint_sha256"] != _sha(Path(checkpoint)):
        raise ShardContractError(f"the eval profile of run {str(ep['run_id'])[:20]} names checkpoint {str(ep['checkpoint_sha256'])[:12]}, not the checkpoint given: "
                                 "a profile from another run, or a checkpoint that changed since it was pinned")
    if bool(ep["native"]) != (ep["dictionary_sha256"] is not None) or (ep["dictionary_sha256"] is None) != (ep["encoder_sha256"] is None):
        raise ShardContractError(f"{path}: the native flag, the dictionary pin and the encoder pin disagree")
    if not _shard_tok_ok(ep.get("shard_tokenizer_sha256")):   # optional: a profile pinned before the field existed has no key
        raise ShardContractError(f"{path}: shard_tokenizer_sha256 must be empty or a 64-character hex sha256")
    return ep


def profile_from_eval(ep, artifacts, dictionary_sha=None, encoder_sha=None) -> "Profile":
    """The scoring Profile for a loaded eval profile: the loaded artifacts (tokenizer sha, valid vocabulary, EOS) must equal the profile's, and the caller's native
    pins must equal it too. A native profile whose caller omits a pin, or gives a pin to a base profile, is refused before any scoring. Native or base mode comes from
    the profile, not from which flags happen to be present. The profile's shard_tokenizer_sha256 (native only) is passed on to the Profile."""
    shard_tok = ep.get("shard_tokenizer_sha256")
    if artifacts.tokenizer_sha != ep["tokenizer_sha256"]:
        raise ShardContractError(f"the loaded tokenizer {str(artifacts.tokenizer_sha)[:12]} is not the profile's {str(ep['tokenizer_sha256'])[:12]}")
    if len(artifacts.lengths) != ep["valid_vocab"]:
        raise ShardContractError(f"the loaded byte table has {len(artifacts.lengths):,} rows; the profile's valid vocabulary is {ep['valid_vocab']:,}")
    eos = getattr(artifacts, "eos_id", None)
    if eos != ep["eos_id"]:
        raise ShardContractError(f"the loaded artifacts' EOS id {eos} is not the profile's {ep['eos_id']}")
    if ep["native"]:
        if dictionary_sha != ep["dictionary_sha256"] or encoder_sha != ep["encoder_sha256"]:
            raise ShardContractError("the profile is native: pass its dictionary sha256 and encoder sha256 (both, equal to the profile's); a missing or other pin is refused")
    elif dictionary_sha is not None or encoder_sha is not None:
        raise ShardContractError("the profile is a base profile: a dictionary or encoder pin does not belong to it")
    elif shard_tok is not None:
        raise ShardContractError("the profile is a base profile: a shards' own tokenizer sha256 (shard_tokenizer_sha256) does not belong to it")
    return Profile(ep["tokenizer_sha256"], eos_id=ep["eos_id"], vocab=ep["valid_vocab"], dictionary_sha=ep["dictionary_sha256"], encoder_sha=ep["encoder_sha256"],
                   shard_tokenizer_sha=shard_tok)


def resolve_profile(artifacts, dictionary_sha, encoder_sha, *, eval_profile=None, checkpoint=None, fixture=False, legacy=False, shard_tokenizer_sha=None):
    """Choose the scoring profile. With --eval-profile: linked to the checkpoint and compared with the loaded artifacts. Without it: only an explicitly labeled
    fixture (a flat test pack) or legacy run is accepted, and the label is recorded in the result; otherwise refused. Returns (Profile, source).
    shard_tokenizer_sha (--shard-tokenizer-sha256, see Profile): with an eval profile the profile's shard_tokenizer_sha256 is used. The caller may leave it
    out or give the same value; a different one (or one the profile does not pin) is refused, not ignored."""
    if eval_profile is not None:
        if checkpoint is None:
            raise ShardContractError("an eval profile is linked to a checkpoint: give the checkpoint")
        ep = load_eval_profile(eval_profile, checkpoint)
        pinned = ep.get("shard_tokenizer_sha256")
        if shard_tokenizer_sha is not None and shard_tokenizer_sha != pinned:
            if pinned is None:
                raise ShardContractError(f"--shard-tokenizer-sha256 {str(shard_tokenizer_sha)[:12]} is given, but the eval profile pins no shards' tokenizer: "
                                         "pin it in the profile (make-profile --shard-tokenizer-sha)")
            raise ShardContractError(f"--shard-tokenizer-sha256 {str(shard_tokenizer_sha)[:12]} is not the eval profile's {pinned[:12]}: leave it out or give the same sha256")
        return profile_from_eval(ep, artifacts, dictionary_sha, encoder_sha), f"eval-profile:{ep['run_id']}"
    if fixture:
        return Profile(artifacts.tokenizer_sha, eos_id=getattr(artifacts, "eos_id", None), vocab=len(artifacts.lengths), dictionary_sha=dictionary_sha,
                       encoder_sha=encoder_sha, fixture=True, shard_tokenizer_sha=shard_tokenizer_sha), "fixture"
    if legacy:
        return Profile(artifacts.tokenizer_sha, eos_id=getattr(artifacts, "eos_id", None), vocab=len(artifacts.lengths), dictionary_sha=dictionary_sha,
                       encoder_sha=encoder_sha, shard_tokenizer_sha=shard_tokenizer_sha), "legacy-unbound"
    raise ShardContractError("no eval profile: pass --eval-profile (pinned for this checkpoint), or label the run --legacy-eval-profile (a historical checkpoint without one) "
                             "or use a flat test pack with --allow-flat-shards")


if __name__ == "__main__":   # python3 shard_contract.py make-profile --checkpoint F --run-id ID --tokenizer-sha H --valid-vocab N --eos-id N [--dictionary-sha H --encoder-sha H [--shard-tokenizer-sha H]] --out FILE
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make-profile"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--tokenizer-sha", required=True)
    ap.add_argument("--valid-vocab", type=int, required=True)
    ap.add_argument("--eos-id", type=int, required=True)
    ap.add_argument("--dictionary-sha")
    ap.add_argument("--encoder-sha")
    ap.add_argument("--shard-tokenizer-sha", help="native only: the tokenizer_sha256 the run's dictionary shards record (the dictionary's tokenizer_p1536.json)")
    ap.add_argument("--out", required=True)
    x = ap.parse_args()
    try:
        prof = make_eval_profile(x.checkpoint, x.run_id, x.tokenizer_sha, x.valid_vocab, x.eos_id, x.dictionary_sha, x.encoder_sha, x.shard_tokenizer_sha)
    except ShardContractError as e:
        sys.exit(f"refused: {e}")
    Path(x.out).write_text(json.dumps(prof, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"eval profile for run {x.run_id}: checkpoint {prof['checkpoint_sha256'][:12]}")
