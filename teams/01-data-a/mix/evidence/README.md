# Evidence files of the D6 proxy runs (PR #1046)

These are the 7 files that back the numbers in `teams/01-data-a/mix/d6_mix_v1.md` and `teams/01-data-a/mix/results/d6_v1/`. They are not stored in the final tree of the repo: the repo guard refuses archives and data files and any file over 5 MB, so (as TSAI asked on #1046, 6 Dec) they are to be published as assets of a release of this repo, and this README keeps their names, sizes and sha256 values and the steps to download and check them (section "Download"). 27,477,439 bytes in all, the largest 10,823,570. They hold ids, counts, scores, hashes and run settings (and one small script in the D7 archive); no document text. Until that release exists, the 7 files can be read from commit `7b0a7b6d3b4642d07ff81cd3ebe0961c40f954be` of PR #1046 (steps in "Download"). Before this PR they sat on the `d6-v1` release of the author's fork. Five of the seven files have the same sha256 as the assets of that release. The two run archives, `d5_runs_v2.tar.gz` and `d7_runs_v1.tar.gz`, were re-packed for this PR and differ from those assets (see the last section), so that release is not a source for them; the sha256 values in the table are the ones of the files to use.

Not to be confused with `teams/01-data-a/mix/results/d6_v1/evidence/`, which holds the leak, F2 and canary checks of the proxy shards.

## The 7 files

| file | bytes | sha256 | contents |
|---|---:|---|---|
| `d6_v1_docs.tar.gz` | 4,766,141 | `ade712ca8357588245effcd95808b90b2248f864b33bf935ab7bf662ef615b39` | Per-document scores of the 16 D6 runs: `<arm>/s<seed>/h1_docs.csv` and `h2_docs.csv.gz`. |
| `d6_v1_metrics.tar.gz` | 6,287,775 | `ab4807ef7afee03a94102a80e6756d8cd05471646fdaeea5363b0eb3f60c6268` | Training curves of the 16 D6 runs: `<arm>/s<seed>/metrics.jsonl` (one line per step, 6,103 steps). |
| `d6_v1_composition_B0_s1234.jsonl.gz` | 952,004 | `4a0f395997bb96f1d0cb61378b0b211fcc508eb020366eb6c0b60652357ff7c6` | Tokens per lane and pack for every step of one run (B0, seed 1234; the other runs did not write this file). |
| `d6_v1_check_docs.tar.gz` | 1,787,438 | `c3829e323b10ba79e0a75bbe6c6bd775e6105e03590181aa02cc735c7d14c6e1` | Per-document scores of the 6 check runs (W1 x 3 seeds, B0 seed 1236, Sswap x 2 seeds): `<arm>/s<seed>/eval/h1_docs.csv` and `h2_docs.csv.gz`. |
| `d5_runs_v2.tar.gz` | 1,910,528 | `22ab61aaf475377077f9e378fa435435c80a5ab5940b44f3a737d4348b768bcb` | The D5 proxy runs (two weight files x seeds 1234, 1235, 1236): manifests, sampler and score summaries, per-document scores, and `analysis.json` / `analysis_summary.csv`. |
| `d7_runs_v1.tar.gz` | 949,983 | `b0c81de2caf7c8b23273cdeff305b09f248d810656f17b67600eaf626877bba8` | The D7 proxy runs (seeds 1234, 1235, 1236): manifests, sampler and score summaries, per-document scores, `analysis.json` / `analysis_summary.csv`, and `recompute_d7.py`. |
| `d6_train_doc_ids.parquet` | 10,823,570 | `327f733b21fc84bfc7c5027dc5f12ff5848a65094203a82fe0cc82395ac454b9` | `pack_id, shard_id, doc_id, n_tokens` of every document in the 40 train shards (1,012,619 documents), the table D5 used to build its weight files. |

## Download

The 7 files go into this folder (`.gitignore` here keeps them, and the `SHA256SUMS` file written below, out of git). Run everything from the repo root. There are two sources; the sha256 check in step 2 is the same for both.

Long-term source: one release of this repo. The release is created by a maintainer from these files.

| | |
|---|---|
| release tag | `d6-v1-evidence` |
| release title | `D6 v1 evidence files (PR #1046)` |
| assets | the 7 files of the table above, with exactly those names, and `SHA256SUMS` (the block in step 2, 7 lines) |
| `RELEASE_URL` | `https://github.com/theschoolofai/era-v5-lab/releases/download/d6-v1-evidence` (each asset is `$RELEASE_URL/<file name>`) |

Until that release exists: the 7 files are in commit `7b0a7b6d3b4642d07ff81cd3ebe0961c40f954be` of PR #1046 (`refs/pull/1046/head` at the time of writing; about 27 MB in all). The final tree of the PR does not hold them; they are in earlier commits of the branch, and the commit above is the one to read them from.

### Step 1: get the 7 files

From the commit (works now):

```bash
E=teams/01-data-a/mix/evidence
C=7b0a7b6d3b4642d07ff81cd3ebe0961c40f954be
FILES="d6_v1_docs.tar.gz d6_v1_metrics.tar.gz d6_v1_composition_B0_s1234.jsonl.gz d6_v1_check_docs.tar.gz d5_runs_v2.tar.gz d7_runs_v1.tar.gz d6_train_doc_ids.parquet"
git fetch --depth 1 --filter=blob:none https://github.com/theschoolofai/era-v5-lab $C
for f in $FILES; do git show $C:$E/$f > $E/$f; done
```

Or, once the release exists:

```bash
E=teams/01-data-a/mix/evidence
RELEASE_URL=https://github.com/theschoolofai/era-v5-lab/releases/download/d6-v1-evidence
FILES="d6_v1_docs.tar.gz d6_v1_metrics.tar.gz d6_v1_composition_B0_s1234.jsonl.gz d6_v1_check_docs.tar.gz d5_runs_v2.tar.gz d7_runs_v1.tar.gz d6_train_doc_ids.parquet"
for f in $FILES; do curl -fL -o $E/$f "$RELEASE_URL/$f"; done
```

### Step 2: check (against the sha256 values in this README; no downloaded checksum file is trusted)

```bash
E=teams/01-data-a/mix/evidence
(
cd $E || exit 1
cat > SHA256SUMS <<'EOF'
ade712ca8357588245effcd95808b90b2248f864b33bf935ab7bf662ef615b39  d6_v1_docs.tar.gz
ab4807ef7afee03a94102a80e6756d8cd05471646fdaeea5363b0eb3f60c6268  d6_v1_metrics.tar.gz
4a0f395997bb96f1d0cb61378b0b211fcc508eb020366eb6c0b60652357ff7c6  d6_v1_composition_B0_s1234.jsonl.gz
c3829e323b10ba79e0a75bbe6c6bd775e6105e03590181aa02cc735c7d14c6e1  d6_v1_check_docs.tar.gz
22ab61aaf475377077f9e378fa435435c80a5ab5940b44f3a737d4348b768bcb  d5_runs_v2.tar.gz
b0c81de2caf7c8b23273cdeff305b09f248d810656f17b67600eaf626877bba8  d7_runs_v1.tar.gz
327f733b21fc84bfc7c5027dc5f12ff5848a65094203a82fe0cc82395ac454b9  d6_train_doc_ids.parquet
EOF
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
)
```

Every line must say `OK`; the block exits non-zero if one does not (and leaves you where you were). A line that says `FAILED`, or a missing file, means the download is wrong; do not use that file. To check one file by hand: `shasum -a 256 <file>` (or `sha256sum <file>`) and compare with the table. This block is also the `SHA256SUMS` to attach to the release.

### Where each file goes

One convention: the downloaded files stay in this folder (not committed). What is unpacked from them goes either into the run folder `teams/01-data-a/mix/results/d6_v1/runs/` (the 16 D6 runs) or into a scratch folder (everything else); none of it is committed. In the table `R=teams/01-data-a/mix/results/d6_v1`, `E=teams/01-data-a/mix/evidence` and `T=$HOME/d6_v1_scratch`, run from the repo root.

| file | unpack | used by |
|---|---|---|
| `d6_v1_docs.tar.gz` | `tar -xzf $E/d6_v1_docs.tar.gz -C $R/runs` (gives `<arm>/s<seed>/h1_docs.csv` and `h2_docs.csv.gz` of the 16 runs, next to each `run_manifest.json`) | `proxy/analyze.py` and the scripts of `$R/scripts/` (steps 1 to 3 of `results/d6_v1/README.md`) |
| `d6_v1_check_docs.tar.gz` | into a scratch folder, not into `runs/`: `mkdir -p $T/check_docs && tar -xzf $E/d6_v1_check_docs.tar.gz -C $T/check_docs` (gives `<arm>/s<seed>/eval/h1_docs.csv` and `h2_docs.csv.gz` of the 6 check runs). `analyze.py` loads every run that has a `h1_docs.csv` under `runs/`, so unpacking these there would put the 6 check runs into the fit of the 16 | `d6_v1_check.py`: the "Check runs" section of `results/d6_v1/README.md` assembles the 22-run folder it needs from `runs/` and this folder. `check/d6_check_runs.py` reads `<arm>/s<seed>/h1_docs.csv` and `h2_docs.csv.gz` flat, not in `eval/`, so for that script the files of this archive need to be copied up one level (an older mismatch between the two layouts; neither script was changed for it) |
| `d6_v1_metrics.tar.gz` | `tar -xzf $E/d6_v1_metrics.tar.gz -C $R/runs` (gives `<arm>/s<seed>/metrics.jsonl`) | training curves; no script of this PR reads it |
| `d6_v1_composition_B0_s1234.jsonl.gz` | `gunzip -c $E/d6_v1_composition_B0_s1234.jsonl.gz > $R/runs/B0/s1234/composition.jsonl` (the file in `$E` stays as it is) | lane and pack tokens of one run; no script of this PR reads it |
| `d5_runs_v2.tar.gz` | into an empty scratch folder, `mkdir -p $T/d5 && tar -xzf $E/d5_runs_v2.tar.gz -C $T/d5` (gives `runs/`, `analysis.json`, `analysis_summary.csv`) | the D5 proxy runs; read only |
| `d7_runs_v1.tar.gz` | into an empty scratch folder, `mkdir -p $T/d7 && tar -xzf $E/d7_runs_v1.tar.gz -C $T/d7` (gives `runs/`, `analysis.json`, `analysis_summary.csv`, `recompute_d7.py`; the script takes a runs folder as its first argument, see its header, and reads `<arm>/s<seed>/eval/` of `B0` seeds 1234, 1235 and 1236 and of the D7 arm in that one folder: the 22-run folder of the "Check runs" section of `results/d6_v1/README.md` plus a copy of `$T/d7/runs/B0+d7_anneal_top10-f1ee3070` works) | the D7 proxy runs; read only |
| `d6_train_doc_ids.parquet` | none, read it in place with pandas or pyarrow | the table D5 used to build its weight files |

Check every file against `SHA256SUMS` before you unpack it, and read a script from an archive before you run it.

## The run manifests were scrubbed of the device name only

The 22 files `teams/01-data-a/mix/results/d6_v1/runs/<arm>/s<seed>/run_manifest.json` (16 D6 runs and 6 check runs) had one field that names the GPU model, `device_name`. It was changed to `"one 80 GB GPU"` in each of them, as TSAI asked on #1046. No other field was changed: after the edit each file was read as JSON next to its old copy, and the two are equal once `device_name` is set to the same value in the old one; the git diff is one line per file. The sha256 values of the old and the new files are in this one table (the old value is the sha256 of the file as it was committed in `fe602aeb`, which had not been edited since the Modal run wrote it). `results/d6_v1/analysis/check/check.json` records the pre-scrub manifest sha256 for 8 runs (B0 s1234, s1235 and s1236; W1 s1234, s1235 and s1236; Sswap s1234 and s1235); those 8 values are the "old" column of the table above, and rerunning `d6_v1_check.py` gives the "new" ones with every other number unchanged.

| arm | seed | old sha256 | new sha256 |
|---|---|---|---|
| Aup | s1234 | `115c96d32d87fa971567f30468313f5010f8135d829d8273568c81ef367c8b7a` | `7a84754b54a32afe21c35a66356c020d62303da8283861616aeab49edb03a252` |
| Aup | s1235 | `91c4244533605e35a9cb156ad29242077179367df86163ba5d135274c33b85ef` | `b74be7f30149642613aae878f8f1e0df949451342ae6b5219180456be9066965` |
| B0 | s1234 | `1442ae42822005b6df22eddc62c8bae72883c86cf358851048060b56df707b7e` | `300a05f83388912bb561dd8a658ecbcf1a16ddc871371eb755b9924c850b97ef` |
| B0 | s1235 | `4638c91afbec556775a4e6ff806b2eb6c3250c38e94e70e712b4865533ff0392` | `ab9779ec20ece3dd2abd1c634e86a58966f750e4cd12804d23b26a13e91e9ca2` |
| B0 | s1236 | `7b0958c35d93efc911b91ab791e5971ac055a06a412b150a2b07beec74dec0fd` | `949c8dc102e77d6dd0fb6fbd926c6ce5675da55e1a6f27ce907c575fa8b6aedd` |
| Cdn | s1234 | `8bda515f9d4b75f2dcd81e399843de48b411c28bdc514a8139dcf2dc16022c6a` | `85ac6cca4dd14f97b688bcac5781a2a610de553f4ccac9971c45c56507dae3eb` |
| Cdn | s1235 | `4fe3a443b94c30cb68f2e278e40adcaa339ff972e46458dcfd95b4dd4598f925` | `5858aa37f89e8531311a6ce33d44aaa677147fc2275541e2322cd030f5c10b59` |
| Cup | s1234 | `b8c9a9d176a67bef6d22c6a84f434f33a2a62ad3f63e4261094863afb3c97d4b` | `9b0e26b9e78a6504b02c98d8650e9c10d4d859f4f9448ee1ebd99c588872b947` |
| Cup | s1235 | `2ff0e2d61b397767a33c3a629620b3dfcf84beb22cff8feb0d7894c841e00e85` | `7a1388a8ba8a96f691a345c59f903593dfdc5f0bf1c957ea4f1f4c2954b832e0` |
| E30C42 | s1234 | `623148c188a29fcaceeab5761d81c1be093ec98b58b8104303d340509977f19d` | `4dca95bd5dfe5370ed47732f285a9c92065e9a2012ff0277ab973ce75c75c71b` |
| E30C42 | s1235 | `82c8484b9023894116eb1bb55f8712f2a0492574ab1b75f3281a3d8bf7e3ce91` | `6fe29cf0f57670a05cce1bb8be4c2bb49e5434c210f2bd13886f60a36c68ac9d` |
| Eup | s1234 | `a592ce894444bcedf8c967fef5b8b2e3a70e8552871196608b0b00aa30d8938b` | `e480ba590050d5143b4f518a3f1b38f254168726baa9b5957d683c28241fa043` |
| Eup | s1235 | `cfd5cd9e73dc1a35cf01997ae9b62d9a4227200698c29ba664110ca4c8127b6b` | `60b869d0afaaaf5105dba8a0b832f36d6031110b964fff2ad40ecabd37a4d345` |
| Mup | s1234 | `40005867982c22b1f14988239622f5fcaf57c62d96a8b0e0995c3d676b1a08cb` | `ef658aa2bfcf98bc91e755797a93abcc0e76582c8d2a697827a59ed4a479f843` |
| Mup | s1235 | `c6e37e1eb94e83750763159f6c08df691f48c31fe1481fa4cc34a92ec416b442` | `d6bd561098586155a3b06fb022544a59066a8096b0e6c65d2b4d060827ebf54e` |
| Sswap | s1234 | `023e3917843653f5a2107d1152e04c60520a828047fc910e49d6607673b62ddd` | `6a38591fe11287666bf98c3cfe6a2e40eec020e46d756055678fb17d0cd119b2` |
| Sswap | s1235 | `1ff08d976de4df0af1bc3bbf41340f236cf3b3e1038d6e4011daa29d7311f2bb` | `9cd8e04c2eb0b453cbdafbf62a2ec82a29db65413d2861ea354ef686c8bda78a` |
| Sup | s1234 | `7db878fc92e51ff40fd07ca65e778f97f2652c5576a30070015c1856caacc2b2` | `90a3b5971f4cc425d733972025122428909b312461ca8909a4ead34507e27233` |
| Sup | s1235 | `4ec341b2e73c48579cff78aa0345c31cbe0e800a4674d8f0a7af634dec31df39` | `641f2f3bed4c6e864de5bad9d262e634174320ee01bfc4efcf9d151c3e2e1a44` |
| W1 | s1234 | `38e66de75a97a7f10155c5ce29d8d593d3355dfb9f31e89787ce25f0265ee0ee` | `396b6623c5e820b23668815772c18d07c8ac69c1154f5d0533a2dd3988cc7154` |
| W1 | s1235 | `4ffc95c8d01f272f875c7386026a23dbe8fca53d8c87b62810cba91d8b4aa53c` | `0c8e795c2cf440deb4d29b1c48b88358fb3965a2285c9fd20941d3475f2a055e` |
| W1 | s1236 | `ca00a74dc0d522460a68492efa668eec8406c9ac36109b0b76cc6fb2496aaa18` | `6ea89815280d4a19d0cf737ba12a9ee97e988f4962c4cd8b1218e34f69e89137` |

## The D5 and D7 archives were re-packed

These two archives differ from the assets of the `d6-v1` release of the author's fork (the older packs, which that release still serves). The archives as first released carried the GPU model name in the `device_name` field of 9 run manifests, and a default path in `recompute_d7.py` that began with a home folder. Both were removed; the archives with the sha256 values of this README name no GPU model and no home folder (checked by listing and searching every member, `.gz` members included).

- The contents changed in two ways. First, in the 9 run manifests inside (6 in `d5_runs_v2.tar.gz`, 3 in `d7_runs_v1.tar.gz`) only `device_name` was changed: it now says `"one 80 GB GPU"` in 8 of them and `"one 141 GB GPU"` in the one run whose card had more memory (`B0+d5_drop_b20-e92365b1`, seed 1235). Each manifest was read as JSON next to its old copy, and the two are equal apart from that one value. Second, the default runs-folder path in `recompute_d7.py` (D7 archive) was made relative: it is now `'d6-runs'`. Nothing else in the script changed, and it still takes the runs folder as its first argument. Run on the same data before and after, it prints the same output and writes the same `d7_recompute.csv`.
- The archive containers were also rewritten. The tar owner fields (user and group ids and names) were cleared to 0 and no names, and the gzip header was rewritten with mtime 0. These are not file contents, but they also change the whole-file sha256.

Every other member (32 of the 38 files in the D5 archive, 17 of the 21 in the D7 archive) has the same bytes as before. Both archives keep the original member order, member mtimes and modes. The archives therefore have new sha256 values, and the old ones (those of the two older packs on the `d6-v1` release of the author's fork) are given here in case someone cites them:

| archive | old bytes | old sha256 (older pack, fork's `d6-v1` release) | new bytes | new sha256 |
|---|---:|---|---:|---|
| `d5_runs_v2.tar.gz` | 1,913,231 | `6245aae03d9df01a5a15eaee8730e3536b94b111431efc49c01e209e66b096ae` | 1,910,528 | `22ab61aaf475377077f9e378fa435435c80a5ab5940b44f3a737d4348b768bcb` |
| `d7_runs_v1.tar.gz` | 951,062 | `e8c6d0b9c836cca6510b7e0c2cffe85d5814dd702c1b4e576cd594583a2499a8` | 949,983 | `b0c81de2caf7c8b23273cdeff305b09f248d810656f17b67600eaf626877bba8` |

The sha256 values of the 9 manifests, old and new:

| arm | seed | archive | old sha256 | new sha256 |
|---|---|---|---|---|
| `B0+d5_down_b20_w050-9b84a558` | s1234 | `d5_runs_v2.tar.gz` | `6a2169bcc72b8280f846e5223b94b439bf0dbd968b5b53dbfa1a6fde7412cc48` | `dbc8413d1c7b3cd2d5cd763b5ab6714241128b449c150dacdbc7ed080a3f00a6` |
| `B0+d5_down_b20_w050-9b84a558` | s1235 | `d5_runs_v2.tar.gz` | `565b4ce7c0c87fdd5d7a0fdc63ffb8d2bdedcd58ff79449ef0f782cd2fcf72e5` | `eeba922c5c84f6dab3a48373cf81273f8ac827f561ced3e93b1d05a959e3864f` |
| `B0+d5_down_b20_w050-9b84a558` | s1236 | `d5_runs_v2.tar.gz` | `6892fe09f117762d46e527ad82c5dc59df500223a966c9fb19ceca85c1810550` | `8ccc5149831c69d7918a33d47c77f9252e9a7e42e6b6bd825e8e4cb1baa6eb36` |
| `B0+d5_drop_b20-e92365b1` | s1234 | `d5_runs_v2.tar.gz` | `f07b19e617375a8082df37c72c80125d36c86be63dd792514cb388923b7a7dae` | `51230f4ba6b71c715d71789ec31a7ebc50192e6bf5606cb712b308ce554c82fc` |
| `B0+d5_drop_b20-e92365b1` | s1235 | `d5_runs_v2.tar.gz` | `919fb82f84ff6a0c756a003fe98cd5955a0ef17a8ceff944d281d66a221f10f9` | `db76c2ed4b3f2b6dbf47c28b65e6831a4354aeb6a44fbda388a9019a63bc95d9` |
| `B0+d5_drop_b20-e92365b1` | s1236 | `d5_runs_v2.tar.gz` | `c352d793c6a63dc4c0c3f252003ee18f3a6ee4658609845e9c48688d2d7ce4e2` | `27c42d102b6ca1e1cb41479513d29906dc36a2ab0bbeb141c7cb50df4a30fd2f` |
| `B0+d7_anneal_top10-f1ee3070` | s1234 | `d7_runs_v1.tar.gz` | `47aeb97be2e77f3735e25789ea1dc390fd962b08a4653f84d23e4e6091fb141f` | `5fd6664a5c6bbabea742b207e6e7b3f9fc266e66f0e248bb06115a5bcf0c7b99` |
| `B0+d7_anneal_top10-f1ee3070` | s1235 | `d7_runs_v1.tar.gz` | `0b2b54d8134d684146d45dccb0a8cf9f29883d312c9b3db0da30ebf07c2f4401` | `1633f637e40b4e9ae4ac809cc000d61f5a8ed116203ef55e957a3a12a940b7f8` |
| `B0+d7_anneal_top10-f1ee3070` | s1236 | `d7_runs_v1.tar.gz` | `2c721bfaa1b2edea976ccc50879c2ff7fd95e2419c0c4af6948f5b8e1d0059c5` | `3302967ea800a2ec403e5ab20b6f6e5c1989eda5a3f079fef43cdd10f1e640e6` |
