**Fresh cleaning-proposal review: `TEJASKUMAR-REDDY-J`**

- Review revision: `218737cf`
- Experimental cleaner: `e5268c3e3ce2ed6b9abcb492f1882c932cfecb01ec7d2c826a9d0495042e1c50`, which I regenerated from this revision and hashed with LF line endings. Windows writes the file with CRLF, which hashes to `62f7edbe…`; the content is the same.
- I reviewed this independently and have not read Aneesha's updated findings.

**Conflict of interest:** I wrote the notebook, issues and web-code route changes (`1d0e1688`, `7f111618`) and the 47,939-row in-memory scan. My votes on those 10 packs are therefore not independent. Please treat Aneesha's votes on them as the independent check.

**What I checked**
- **Tests:** 374 onboarding tests pass at `218737cf`.
- **Changes:** I read the diff from `7f111618` to `218737cf`: the markup replay refresh, the OPC/notebook/issues sample, the messages adapter and the Nemotron sample.
- **Extra probes:** I ran 28 cases of my own through `ExperimentalProfile` in both modes. All were idempotent. The exceptions below come from these probes.
- **Gold/harm:** not performed.

**Votes**

`pack_id(s) | reviewed revision/hash | vote | reason | exceptions`

1. `b2-starcoderdata-other-languages-{awk,batchfile,cmake,dockerfile,makefile,powershell,shell,tcsh}` | `218737cf` / `e5268c3e` | **PROCEED_TO_INTEGRATION_CANDIDATE**
   - **Reason:** These keep login targets for ssh, scp, rsync, sftp, psql and mysql. That holds with the `$`, `!`, `%sx`, `sudo` and `.exe` prefixes, with options, jump hosts and prompts, and for argv lists, `git@<host>:` remotes and driver URLs (`mysql+pymysql`, `mongodb+srv`). Template passwords are kept. Contact emails, URL passwords and URL users that look like tokens are masked. A second pass changes nothing.
   - **Exceptions:**
     - (a) Logins outside the recognised command forms are still masked as `<EMAIL>`. Examples: `mosh`, `ansible -u`, ssh_config `ProxyJump` lines, logins in comments and in keyword arguments. This loses preservation but leaks nothing.
     - (b) The placeholder exemption is too broad. It keeps shell defaults such as `${DB_PASS:-<literal>}` and real passwords that start with `$` (for example `$ecret…`). Fix: exempt only `${NAME}`, with no default part.
     - (c) Any address in an ssh-target or prompt position is kept, consumer-mail domains included.
     - (d) The pinned `_F1_FILE_END` keeps real addresses whose top-level domain is `.rs`, `.md` or `.py` (for example `.ac.rs`). The pinned email-only F1 already does this.
     - (e) A URL user of 20 or more characters that contains a digit is masked as `<SECRET>`, even when it is a long CI login.
   - No secret rules are transferred.

2. `b2-starcoderdata-other-languages-{html,markdown,restructuredtext,tex,rmarkdown,literate-agda,literate-coffeescript,literate-haskell}` | `218737cf` / `e5268c3e` | **PROCEED_TO_INTEGRATION_CANDIDATE**
   - **Reason:**
     - Prose F1 masks emails, phones and addresses in prose, in HTML comments and `<script>` strings, in `mailto:` and in TeX `\texttt`.
     - It also catches strings inside fenced code, R chunks and Bird-style literate Haskell.
     - Code, math, indentation and fences survive.
     - The 124-row replay at `e5268c3e` keeps every row unchanged.
   - **Exceptions:**
     - (a) A login in a plain prose sentence (for example "Run ssh user@host to connect") is masked. Only command lines and code spans are protected.
     - (b) Math is kept verbatim by design, so a private value inside `$…$` survives.
     - (c) Spelled-out addresses (`name dot x at y dot com`) are not caught. This is inherited from the pinned rule.
     - (d) The new B2 file-name exemption now applies on the prose route too. That newly keeps `.rs`/`.md`/`.py` addresses there, which the pinned prose F1 did not. Fix: limit the exemption to retina names, `@\d+x\.(png|jpe?g|gif|webp|svg)`.
     - (e) All 124 sampled rows came back unchanged. That shows no regression, but it never exercises masking. The behaviour claims rest on the synthetic controls.
     - (f) The converted manifest and Parquet part hashes differ from the original run, and the cause has not been investigated. It should be explained before integration, but it does not block this proposal. Literate Agda has only 4 sampled rows.

3. `b2-opc-fineweb-code-corpus` | `218737cf` / `e5268c3e` | **PROCEED_TO_INTEGRATION_CANDIDATE**
   - **Reason:** This uses the markup/prose route. The scan covered 6,000 rows and changed 112 rows. I reviewed all 112: the changes are emails (mostly mailing-list `name at domain` addresses), one phone number and one street address, with no damage to code. The 24 seeded rows are unchanged.
   - **Exceptions:** 2(a) and 2(d) apply here too. 2(a) matters more for this pack, because tutorials often write ssh commands in prose.

4. `b2-starcoderdata-github-issues`, `b2-starcoder2data-extras-issues-kaggle-issues`, `b2-issues-kaggle-notebooks-issues`, `b2-the-stack-github-issues` | `218737cf` / `e5268c3e` | **PROCEED_TO_INTEGRATION_CANDIDATE**
   - **Reason:** These use the login-safe email-only route; upstream already masks emails, IPs and keys. The scan differences are only kept logins and URL tokens or passwords now masked as `<SECRET>`. 96 seeded rows are unchanged.
   - **Exceptions:**
     - The four packs overlap. Choosing among them is a dedup and volume decision **that depends on TSAI**.
     - Two licence questions must be settled before any pack-table row: the licence text marked "not stated on card" for the Kaggle and issues packs, and the `license_source` conflict for `b2-the-stack-github-issues`.
     - 1(b), 1(c) and 1(d) apply here too.

5. `b2-starcoderdata-jupyter-jupyter-structured-clean-dedup`, `b2-starcoder2data-extras-issues-kaggle-kaggle` | `218737cf` / `e5268c3e` | **PROCEED_TO_INTEGRATION_CANDIDATE**
   - **Reason:** These use the login-safe email-only route. 48 seeded rows are unchanged, and the Kaggle pack reproduces the committed pilot's bytes and assets. I reviewed the scan differences.
   - **Exceptions:** Same as 1(a) through 1(e).

6. `b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-python` | `218737cf` / `e5268c3e` | **PROCEED_TO_INTEGRATION_CANDIDATE**
   - **Reason:** There is no seeded Parquet sample, but the in-memory scan covered 5,833 Python rows and changed 16 rows, all reviewed: URL secrets masked as `<SECRET>` and emails.
   - **Exceptions:** A seeded sample filtered by `lang` is needed before any conversion volume is agreed.

7. `b2-starcoderdata-jupyter-jupyter-scripts-dedup-filtered-julia`, `…-r` | `218737cf` / `e5268c3e` | **CHANGES_NEEDED** (evidence, not rules)
   - **Reason:** There are no seeded rows, and the scan held only 60 Julia and 46 R rows. That is too thin to support the claimed behaviour. These packs need a seeded sampling design filtered by `lang`.
   - **Exceptions:** The route is the same as the Python pack's. How large a sample to take **depends on TSAI's volume answer**.

**Nemotron-SFT-Math-v4 messages adapter** (`adapters.py`, sha `195858c8…`)
- **Tool calls and outputs left out: CHANGES_NEEDED.**
  - The strict roles and the rule that author and URL columns are never read are good.
  - The problem is the result: the remaining reasoning refers to code and output that are no longer there ("check by running code … the result agrees"). These texts are incoherent (2 of the 24 sampled rows).
  - Recommendation: drop tool-using trajectories for now, as the simplest option. If those rows are worth keeping, render the calls and outputs as fenced code and output blocks instead. Whether to pretrain on chain-of-thought at all **depends on TSAI**.
- **`DA-C8-002` dropped 1 of 24 rows: CHANGES_NEEDED.**
  - The drop is a false positive: the rule was built for layout lost from web-extracted math, and here it fired on a long arithmetic sum in model reasoning.
  - Do not transfer the rule to model-generated reasoning. Either exempt this source or apply the rule only to `problem`.
- **Still open, and not cleaning decisions:** author attribution for CC BY / CC BY-SA, and the ShareAlike terms for the Math StackExchange rows.

**Waiting on TSAI** (yesterday's scope, volume and adoption questions)
- Which issues pack to keep and how much volume
- Sample size for Julia and R
- Chain-of-thought and tool trajectories in pretraining
- Licence statements for the Kaggle and issues packs
- Production adoption

A proceed vote here only lets the proposal advance to an integration candidate. It does not grant production or training approval. Gold/harm was not performed.
