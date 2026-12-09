"""A long-lived client of KE2's `supertok_enc serve` (#1510's encoder v2), for any script that runs the encoder from Python.

  with ServeWorker(command, field="text", eos_id=130822, check=True, binary=path) as worker:
      for e in worker.encode_batch(texts):
          e.ids, e.n_bytes_nfc, e.n_bytes_raw, e.round_trip

The one worker class (TSAI's review of #1536): Team 3's CmdEncoder (dict_checks.py, #1509), KE2's UnitTokenizer (tokenize_stage.py, #1540)
and the shard scripts all run the encoder through this, so there is one subprocess and protocol implementation. It holds no path, size,
id or pin of anyone's: the command and its values are the caller's.

command   the whole command line, a list of words or a string split as a shell would: [launcher words] <supertok_enc> serve unit
          <tokenizer_p1536.json> <tables> <threads> <EOS id, or -1 for none> <text field> [check]
field     the command's text field: each document is sent as {field: text}
eos_id    the command's EOS argument, or None for -1. With an EOS each document's ids end with it (counted in n_tokens), and a reply
          without it is refused; the caller cuts it off if it does not want it (e.ids[:-1])
check     True when the command ends with `check`: the reply then has a round-trip flag per document (1: the bytes of the emitted ids
          are the normalized text); False for the plain reply (round_trip None)
field, eos_id and check are required and must agree with the command (a mismatch is refused before the worker starts): nothing here
has a default for a stage value (TSAI, 6 Dec). binary: the encoder's file, for its sha256 (`sha256`, None without it). error: the
exception class raised (default ServeError), so a caller can keep its own.
Three guards KE2's UnitTokenizer had, each off unless the caller gives it: vocab_size (an id at or above it is an error: the encoder
must stay inside the dictionary), max_batch_bytes (a batch of texts is cut into batches of at most that many UTF-8 bytes of text, a
document never split, so one call cannot send the worker an unbounded batch), and log_path (the worker's stderr goes to that file and is
kept; otherwise to a temporary file that goes away).

The protocol (#1510's main.rs): stdin, one JSON object per document, a batch ended by an empty line; end of input ends the worker (exit 0).
stdout, per batch, little endian: magic u32 (0x53544b31, or 0x53544b32 with `check`), n_docs u32, per document n_tokens u32, n_bytes_nfc
u64, n_bytes_raw u64 (and with `check` round_trip u32), then every id of every document as u32. Exit 2: a line is not JSON or lacks the
field; 3: an id outside the table; 4: units_bytes.pkl and meta.json disagree on V; all before any output for that batch. One status line
per batch goes to stderr: here into a temporary file (a pipe nobody reads would fill and stop the worker), whose end goes into errors.
"""
import hashlib
import json
import shlex
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

MAGIC, MAGIC_CHECK = 0x53544B31, 0x53544B32
EXIT_MEANING = {2: "a line was not JSON or had no text field", 3: "an id was outside the table", 4: "units_bytes.pkl and meta.json disagree on V"}


class ServeError(Exception):
    """The worker could not be started, stopped or understood."""


class Encoded(NamedTuple):
    ids: np.ndarray  # uint32: the document's ids (the EOS last, when the worker writes one)
    n_bytes_nfc: int  # UTF-8 bytes of the normalized text the ids stand for
    n_bytes_raw: int  # UTF-8 bytes of the text given
    round_trip: Optional[bool]  # with `check`: the bytes of the ids are the normalized text; None without


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def command_problem(words, field, eos_id, check):
    """Why the command does not say what field, eos_id and check say, or None."""
    if "serve" not in words:
        return "the command has no `serve`"
    rest = words[words.index("serve") + 1:]
    if len(rest) < 7 - (not check) or rest[0] != "unit":
        return f"the command after `serve` is {rest}; expected unit <tokenizer> <tables> <threads> <eos> <field>" + (" check" if check else "")
    if rest[4] != str(-1 if eos_id is None else eos_id):
        return f"the command's EOS is {rest[4]!r}, the eos_id given is {eos_id!r}"
    if rest[5] != field:
        return f"the command's text field is {rest[5]!r}, the field given is {field!r}"
    if (rest[6:] == ["check"]) != bool(check) or len(rest) > 7:
        return f"the command ends {rest[6:]}, but check is {check!r}"
    return None


class ServeWorker:
    """`supertok_enc serve` as a long-lived worker: the tables load once, then batches go over its stdin and stdout (see the module text)."""

    def __init__(self, command, *, field, eos_id, check, binary=None, env=None, error=ServeError, vocab_size=None, max_batch_bytes=None, max_doc_bytes=None, log_path=None):
        self.error = error
        words = shlex.split(command) if isinstance(command, str) else [str(w) for w in command]
        if not isinstance(field, str) or not field:
            raise error(f"the text field {field!r} is not a name")
        if eos_id is not None and (not isinstance(eos_id, int) or isinstance(eos_id, bool) or eos_id < 0):
            raise error(f"the EOS id {eos_id!r} is not an id (None for no EOS)")
        if not isinstance(check, bool):
            raise error(f"check {check!r} is not True or False")
        for name, value in (("vocab_size", vocab_size), ("max_batch_bytes", max_batch_bytes), ("max_doc_bytes", max_doc_bytes)):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise error(f"{name} {value!r} is not a whole number of 1 or more (None: no limit)")
        problem = command_problem(words, field, eos_id, check)
        if problem:
            raise error(problem)
        self.vocab_size, self.max_batch_bytes, self.max_doc_bytes, self.log_path = vocab_size, max_batch_bytes, max_doc_bytes, log_path
        self.command, self.field, self.eos_id, self.check = words, field, eos_id, check
        self.binary = Path(binary) if binary is not None else None
        self.sha256 = sha256_file(self.binary) if self.binary is not None else None
        self._reported = False  # the worker's death has been raised once: closing it does not raise it again
        self._err = open(log_path, "w+b") if log_path is not None else tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(words, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err, env=env)
        except OSError as e:
            self._err.close()
            raise error(f"the encoder {words[0]} did not start: {e}") from None

    def _died(self, doing):
        self._reported = True
        code = self.proc.wait()
        self._err.seek(0)
        tail = self._err.read()[-400:].decode("utf-8", "replace").strip()
        return self.error(f"the encoder stopped (exit {code}: {EXIT_MEANING.get(code, 'unknown')}) while {doing}" + (f": {tail}" if tail else "")
                          + (f" (its stderr is in {self.log_path})" if self.log_path is not None else ""))

    def _read(self, n):
        data = self.proc.stdout.read(n)
        if len(data) != n:
            raise self._died("its reply was read")
        return data

    def encode_batch(self, texts):
        """[Encoded] for the texts, in order, each document alone (no context across documents). With max_batch_bytes a long list is sent
        as several batches, each of at most that many bytes of text (a document is never split); the result is the same. A document alone over
        max_doc_bytes (when set) is refused with the worker's error before any batch is sent.
        The result holds the ids of every text of the call, so the caller bounds a call by bytes (shard_writer.ENCODE_BATCH_BYTES, V3-PA-003): max_batch_bytes
        only splits what goes over the wire."""
        out, cur, size = [], [], 0
        for text in texts:
            n = len(text) if text.isascii() else len(text.encode("utf-8", "surrogatepass"))
            if self.max_doc_bytes is not None and n > self.max_doc_bytes:   # refused before anything is sent: no encoder work, no silent cut (V2-PA-005)
                raise self.error(f"a document of {n} UTF-8 bytes is over max_doc_bytes {self.max_doc_bytes}: the caller must leave it out before encoding")
            if cur and self.max_batch_bytes is not None and size + n > self.max_batch_bytes:
                out += self._one_batch(cur)
                cur, size = [], 0
            cur.append(text)
            size += n
        return out + self._one_batch(cur) if cur else out

    def _one_batch(self, texts):
        lines = b"".join(json.dumps({self.field: t}, ensure_ascii=False).encode("utf-8") + b"\n" for t in texts) + b"\n"
        try:
            self.proc.stdin.write(lines)
            self.proc.stdin.flush()
        except OSError:
            raise self._died("a batch was sent") from None
        magic, n = struct.unpack("<II", self._read(8))
        expected = MAGIC_CHECK if self.check else MAGIC
        if magic != expected or n != len(texts):
            raise self.error(f"the encoder's reply has magic {magic:#x} and {n} documents; expected {expected:#x}"
                             f"{' (the `check` reply)' if self.check else ''} and {len(texts)}")
        fmt = "<IQQI" if self.check else "<IQQ"
        meta = [struct.unpack(fmt, self._read(struct.calcsize(fmt))) for _ in range(n)]
        ids = np.frombuffer(self._read(4 * sum(m[0] for m in meta)), dtype="<u4")
        if self.vocab_size is not None and len(ids) and int(ids.max()) >= self.vocab_size:
            raise self.error(f"an id outside the vocabulary came back (id {int(ids.max())}, vocabulary {self.vocab_size})")
        out, at = [], 0
        for m in meta:
            count, nfc, raw, flag = m[0], m[1], m[2], (m[3] if self.check else None)
            doc = ids[at:at + count].astype(np.uint32)
            at += count
            bad_flag = self.check and flag not in (0, 1)
            bad_eos = self.eos_id is not None and (count == 0 or int(doc[-1]) != self.eos_id)
            if bad_flag or bad_eos:
                raise self.error(f"the encoder gave a document with flag {flag} and {count} ids, ending in {int(doc[-1]) if count else None}"
                                 + (f", not the EOS {self.eos_id}" if self.eos_id is not None else ""))
            out.append(Encoded(doc, nfc, raw, bool(flag) if self.check else None))
        return out

    def close(self, timeout=None):
        """End the worker (EOF on its stdin) and check it exited 0, unless its death was already raised. timeout: seconds to wait for it
        to stop (None: as long as it takes); a worker still running then is killed and the error says so."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            code = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.abort()
            raise self.error(f"the encoder did not stop within {timeout} s of the end of its input; it was killed") from None
        if code != 0 and not self._reported:
            raise self._died("it was closed")
        self._err.close()

    def abort(self):
        """Stop the worker now (a run that is already failing: its exit status is no news)."""
        self.proc.kill()
        self.proc.wait()
        self._err.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:  # do not hide the error that is raised with another
            self.abort()
