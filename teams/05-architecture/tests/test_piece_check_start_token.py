"""piece_check.py follows the production start token: EOS (130822) is the first input of each document (#1457).

Team 6's #1457 (merged 5 Dec) made EOS the start token of the production loader: its config keeps the name
bos_id, with the EOS id as its value. The format's pieces must start the same way, or --check of Team 6's
production pieces fails on the first input of every document. --start-token 130725 keeps the old BOS, to check
pieces made before #1457. CPU only; numpy, plus PyYAML and Team 6's dataio for the last test (skipped without).
"""
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

LAB = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab5" / "packed_rows"))
import piece_check  # noqa: E402

EOS, BOS = piece_check.EOS, piece_check.BOS
DOCS = [[11, 12, EOS], [13, EOS], [14, 15, 16, 17, 18, EOS]]
T6_CONFIG = LAB / "teams" / "06-performance" / "configs" / "mixture" / "stage1_placeholder.yaml"


def write_shard(folder):
    """A pre-R5 G1 shard of DOCS (header slots 3-10 zero), with its .json and .idx.npy."""
    folder = Path(folder)
    tokens = [t for d in DOCS for t in d]
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20261025, 2, len(tokens)]
    path = folder / "x-train-000000.bin"
    path.write_bytes(header.tobytes() + np.asarray(tokens, dtype="<u4").tobytes())
    np.save(folder / "x-train-000000.idx.npy", np.cumsum([0] + [len(d) for d in DOCS]).astype(np.int64))
    path.with_suffix(".json").write_text(json.dumps({"token_count": len(tokens), "eos_token_id": EOS}))
    table = folder / "bytes.npz"
    lengths = np.arange(131072) % 7 + 1                       # stand-in byte lengths
    np.savez(table, bytes=np.zeros((131072, 1), dtype=np.uint8), lengths=lengths)
    return path, table, lengths


def run(*args):
    """piece_check.main() with these arguments: (exit code, stdout)."""
    import contextlib
    import io
    out, argv = io.StringIO(), sys.argv
    sys.argv = ["piece_check.py", *map(str, args)]
    try:
        with contextlib.redirect_stdout(out):
            try:
                piece_check.main()
                code = 0
            except SystemExit as e:
                code = e.code or 0
    finally:
        sys.argv = argv
    return code, out.getvalue()


class StartToken(unittest.TestCase):
    def test_start_token_is_team6_production_value(self):
        """START is EOS, and it is the bos_id of Team 6's production loader config (#1457)."""
        self.assertEqual(piece_check.START, EOS)
        text = T6_CONFIG.read_text(encoding="utf8")
        bos_id = int(re.search(r"^\s*bos_id:\s*(\d+)", text, re.M).group(1))
        self.assertEqual(bos_id, piece_check.START)

    def test_pieces_start_with_eos(self):
        """Default: the first piece's first input is EOS; a later piece starts with the previous target."""
        pieces = piece_check.format_pieces(DOCS[2], 4, np.arange(200))
        self.assertEqual([p["input_ids"] for p in pieces], [[EOS, 14, 15, 16], [17, 18]])
        self.assertEqual([p["targets"] for p in pieces], [[14, 15, 16, 17], [18, EOS]])
        self.assertEqual(pieces[1]["byte_lengths"], [18, 0])      # EOS as a target still counts 0 bytes

    def test_old_bos_on_request(self):
        """bos=BOS gives the pieces of the format before #1457; only the first input changes."""
        new = piece_check.format_pieces(DOCS[2], 4, np.arange(200))
        old = piece_check.format_pieces(DOCS[2], 4, np.arange(200), bos=BOS)
        self.assertEqual(old[0]["input_ids"], [BOS, 14, 15, 16])
        self.assertEqual(old[1:], new[1:])
        self.assertEqual({k: v for k, v in old[0].items() if k != "input_ids"},
                         {k: v for k, v in new[0].items() if k != "input_ids"})

    def test_cli_out_and_check(self):
        """--out writes EOS-first pieces; --check accepts them, refuses BOS-first ones (exit 1, position 0), and
        accepts the BOS-first ones with --start-token 130725."""
        with TemporaryDirectory() as d:
            shard, table, _ = write_shard(d)
            common = ["--shard", shard, "--byte-table", table, "--seq-len", 4, "--docs", 0, 1, 2]
            ours, old = Path(d) / "ours.json", Path(d) / "old.json"
            self.assertEqual(run(*common, "--out", ours)[0], 0)
            self.assertEqual(run(*common, "--start-token", BOS, "--out", old)[0], 0)
            pieces = json.loads(ours.read_text())
            self.assertTrue(all(p["input_ids"][0] == EOS for p in pieces if p["piece"] == 0))
            self.assertEqual(run(*common, "--check", ours), (0, "document 0: matches\ndocument 1: matches\n"
                                                                  "document 2: matches\n"))
            code, out = run(*common, "--check", old)
            self.assertEqual(code, 1)
            self.assertIn("document 0: piece 0, input_ids: differs at position 0 (format 130822, other 130725",
                          out)
            self.assertEqual(run(*common, "--start-token", BOS, "--check", old)[0], 0)

    def test_other_start_tokens_refused(self):
        with TemporaryDirectory() as d:
            shard, table, _ = write_shard(d)
            import contextlib
            import io
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code, _ = run("--shard", shard, "--byte-table", table, "--start-token", 0)
        self.assertEqual(code, 2)                                  # argparse: only 130822 or 130725
        self.assertIn("invalid choice", err.getvalue())

    def test_same_pieces_as_team6_rule(self):
        """Our pieces equal Team 6's own copy of the #890 rule (test_mixture_cli.format_pieces, EOS first)."""
        sys.path[:0] = [str(LAB / "teams" / "06-performance"), str(LAB / "teams" / "06-performance" / "correctness")]
        try:
            from test_mixture_cli import format_pieces as team6_pieces
        except ImportError as e:
            self.skipTest(f"Team 6's test module cannot be imported here ({e})")
        lengths = np.arange(200)
        for doc in DOCS:
            for seq_len in (1, 2, 4, 16):
                self.assertEqual(piece_check.format_pieces(doc, seq_len, lengths), team6_pieces(doc, seq_len, lengths))


if __name__ == "__main__":
    unittest.main()
