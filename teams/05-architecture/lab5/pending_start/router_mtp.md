# Loss-free router balance and MTP, at the production config

shivman, Team 5.

Status: the tests are in #1291 (T05 R3), merged 6 Dec 2026. This file claims no result.

Evidence for starting: the Group 5 note on 3 Dec 2026, 5:39 PM IST, item 3. It asks for the loss-free router balance test and the MTP block test at the production config, on CPU. Due Sat 5 Dec 2026, 6:00 PM IST.

#1291 runs both on CPU against the production files, and each run prints the values it used, as TSAI's rule of 6 Dec asks. Its own text says the MTP tests use stand-ins until `block.py`, `rope.py` and `gsa.py` are released. Config v1 is unchanged: it has no model size, and `data.seq_len` is empty.
