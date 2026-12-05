# Same weights twice: a second rebuild with a different held-out file

Both runs: the README's rebuild command, seed 1234, torch 2.15.0, CPU. The second run (run id `step0-fast`) used a
one-document held-out file (sha256 `a0a987c81d7715e885015d6bf1a7a6dee5734bca3a2f387830347115b3ad8e48`, 1 document, not committed) instead of
`heldout_v1.jsonl`, so its step-0 eval took seconds. Its bpb is not comparable and not used.

```
rebuild (heldout_v1, torch 2.15.0)       231ff6e4fe7ce9b61c3a5a315f7d19f04282c9dbdea25a2f69d47af6df222c76
step0-fast (1-doc held-out, torch 2.15.0) 231ff6e4fe7ce9b61c3a5a315f7d19f04282c9dbdea25a2f69d47af6df222c76
control (heldout_v1, torch 2.14.1)       231ff6e4fe7ce9b61c3a5a315f7d19f04282c9dbdea25a2f69d47af6df222c76
```

All three `main/step_00000000-e1/__0_0.distcp` files are 1,460,825,554 bytes.
