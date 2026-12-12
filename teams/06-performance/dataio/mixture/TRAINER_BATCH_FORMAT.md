# The batch the Trainer reads, and a reference adapter from MixtureLoader pieces (KE2, 7 Dec 2026)

Source: `v5/train.py` (Trainer), `v5/data/loader.py` (Batch), `v5/model/model.py` (forward), as in the production fold tree. Checked by running 1,000 steps with the adapter below on real shards of the final dictionary.

## 1. What `loader.next()` must return

A `Batch` (a dataclass; any object with these attributes works), one per micro-batch, for this rank's rows only:

| Field | Shape and dtype | Meaning |
|---|---|---|
| `tokens` | `[rows, T + 1 + D]`, int64 | Token ids of the row. `T` is the sequence length the model sees, `D` is `mtp_depths` of the model config (3 in the stages). Position `t` is the input; position `t + 1` is the next-token target; position `t + 1 + j` is the target of MTP depth `j` (`j = 1..D`). So the last `1 + D` positions only ever appear as targets. |
| `mask` | `[rows, T + 1 + D]`, bool | True = a real token. A target at a False position is left out of the NTP loss and of every MTP loss (the loss is the mean over kept positions; all False gives loss 0 and zero gradients). Padding is False. The first `T` columns are also the attention mask of the inputs (`attention_mask = mask[:, :T]`). |
| `doc_ids` | `[rows, T + 1 + D]`, int32 | Document id of every position, 1 or more for a real token (0 for padding). Attention is blocked between different ids (`doc_ids[:, :T]`). An MTP target at depth `j` counts only if `doc_ids[t] == doc_ids[t + 1 + j]`, so a target from another document is never used. Ids only need to differ between neighbouring documents of one row. |
| `prev_slot` | `[rows]`, int32 | For the Memory Stream carry: the row index (the slot) that the same stream had in the previous batch, or -1 for a new stream. The Trainer gathers `memory_state = prev_mem[prev_slot]` and uses zeros where it is -1. At world 1 it indexes the whole previous batch, at world greater than 1 it is rank-local. A loader that does not continue streams row by row sets all -1 (every row is a new stream). |
| `group` | list of `rows` strings | A label per row (pack or lane). Not used by the loss. |
| `hash` | str | sha256 of the batch contents, for logs. |
| `bag_*` | None | Only for TST batches (bags of tokens). Leave None. |

Also needed on the loader object itself: `B` (rows), `T`, `extra` (must equal `D + 1`; the Trainer refuses another value), `rank`, `world`, and the methods `next()`, `next_batch_id()` (any JSON-able id of the next batch; the checkpoint library compares it after a restore), `state_dict()`, `load_state_dict(state)`, `add_skip(k)`. `start_prefetch(n)` is optional.

The model returns `loss = ntp + mtp_weight * mean(mtp_j)`, where `ntp` is the cross entropy of `tokens[:, 1:T+1]` and `mtp_j` that of `tokens[:, 1+j:1+j+T]`.

What does not match the MixtureLoader: it returns packed pieces (`input_ids`, `targets` with -100, `byte_lengths`, `doc_ids`, `pos_ids`, each `[rows, L]`), with no tokens beyond `L` for the MTP depths, no `mask` and no `prev_slot`. Something has to turn pieces into rows of the format above.

## 2. Reference adapter (used in the 1,000-step real-data smoke)

Rule: a piece is a window of one document: its first input (the BOS, which is the EOS id at a document start, or the token before the window) followed by its targets. The adapter writes each piece as `[first_input, target_0, ..., target_n-1]`, gives it one document id, and places pieces end to end in the row up to `T + 1 + D` tokens; the rest is padding (mask False, doc id 0). Targets of a piece therefore never cross into the next piece (their doc ids differ). The tail of a row holds `D + 1` fewer predictable positions than a plain stream, which is the usual cost of MTP.

```python
import hashlib
import numpy as np
from v5.data.loader import Batch
from dataio.mixture import fields

class Adapter:
    """MixtureLoader batches (pieces) to v5 Batch rows. rank 0, world 1 here; a rank-local version takes its own rows."""
    rank, world = 0, 1

    def __init__(self, mixture_loader, rows, seq_len, mtp_depths):
        self.ml, self.B, self.T, self.extra = mixture_loader, rows, seq_len, mtp_depths + 1

    def _convert(self, tb):
        f = fields(tb)
        inp, tgt, did = f["input_ids"].numpy(), f["targets"].numpy(), f["doc_ids"].numpy()
        R, W = inp.shape[0], self.T + self.extra
        tok = np.zeros((R, W), np.int64); msk = np.zeros((R, W), bool); dd = np.zeros((R, W), np.int32)
        for r in range(R):
            pos = 0
            for d in np.unique(did[r][did[r] > 0]):              # pieces in the row, doc_id 0 is padding
                idx = np.nonzero(did[r] == d)[0]
                seq = np.concatenate([inp[r, idx[:1]], tgt[r, idx]])[:W - pos]
                tok[r, pos:pos + len(seq)] = seq
                msk[r, pos:pos + len(seq)] = True
                dd[r, pos:pos + len(seq)] = d
                pos += len(seq)
                if pos >= W:
                    break
        return tok, msk, dd

    def next(self):
        tok, msk, dd = self._convert(self.ml.next())
        return Batch(tokens=tok, doc_ids=dd, mask=msk, prev_slot=np.full(self.B, -1, np.int32),
                     group=["mix"] * self.B, hash=hashlib.sha256(tok.tobytes()).hexdigest())

    def next_batch_id(self): return self.ml.next_batch_id()
    def state_dict(self): return self.ml.state_dict()
    def load_state_dict(self, s): self.ml.load_state_dict(s)
    def add_skip(self, k): self.ml.add_skip(k)
```

Notes for whoever owns the adapter:
- `T` here is the model's sequence length and must equal the model stage's `seq_len`; the mixture stage's `seq_len` and `rows` must match it (the smoke used 256 and 32). A row then holds about `T + number of pieces` real tokens, so roughly T real tokens plus one context token per piece, cut at `T + 1 + D`.
- `prev_slot` is all -1: the Memory Stream starts from zeros every step. If rows should continue streams across batches, the loader has to say which previous row each row continues; the MixtureLoader does not give that.
- Two EOS ids in a row appear in decoded text where one document ends (its last target is EOS) and the next piece starts (its first input is the BOS, which is also EOS). The mask and doc ids treat them as belonging to different documents; this is expected.
- The MixtureLoader also needs, for the final dictionary, a byte table `.npz` with keys `bytes`, `lengths`, and `tokenizer_sha256` equal to the manifest's `tokenizer_sha256` (the p1536 sha), and it does not check the dictionary sha256 or the header slots 3 to 10 of a shard (reported to Team 6).
