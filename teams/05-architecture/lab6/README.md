# Lab 6: TST contract

The production trainer calls `tst_contract.py`.

- A bag is scored only when the input bag and the next bag sit inside one document. Padding (document id 0) is not a document.
- The bag loss is one log-softmax, then a uniform mean over the bag. The sampled head stays a switch and needs a scorer supplied by the caller.
- Training uses that bag loss only on the dense seed, for the first fraction of steps. After that it uses the normal next-token loss.
- Evaluation uses the normal next-token loss on every step.
- Two ranks that load one saved state and score the same next batch get the same loss.

Session 20 names s=16 and r=0.6 for the dense seed. Those values are not stored in this file. `data.seq_len` is not set here. The week-2 trainer still uses its older TST recipe. This contract does not replace that recipe.
