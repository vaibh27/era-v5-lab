# SFT decontamination report

Run for G10 on 2026-12-04. Every set was checked against Team 9's benchmark fingerprints **v32** with the **full set** (no `--benchmarks`, `--tags` or `--exclude`), and scanned for canaries.

- **set_sha256:** `6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`
- **Tools:** `teams/09-evaluation/decontam/decontam_check.py` and `canary_scan.py`, lab main `bbb6e3ba`. sha256 of the files used:
  - `canary_scan.py`: `ae9b215c531efc551d4f86af49daf35fc4f15a552ca7ef609d5e84db9d5d089c`
  - `decontam_check.py`: `482ab3f9037c31cf864b1a49cb791711c510061b4c9e6f4e15aff2f300d2b528`
  - `fpset.py`: `07ae1cf867fd8e1df1a3656891f669e4c5b0cbe89eda8e2630c42d710f4118ae`
  - `lab_canary.py`: `373536a777c9f16367cf6affcc2cc6243755ac23e75850a2624eadf65918ea09`
  - `normalize.py`: `570dcb820ac2ae6c667b1abc5ea1d781a6795aa42a7735aa94377e756d7d70e9`
- **Runner and reconciliation:** `sft/decontam_run.py`; this file is written by `sft/decontam_report.py`.
- **Sets run:** 18. **Rows in:** 14,482,505. **Removed (flagged or canary):** 19,024 (0.13%). **Kept:** 14,463,481.
- **Gate:** coverage (TSAI ruling on TSAI-6, #1148, 3 Dec): a document is removed when its max_coverage is 0.10 or higher, or when it has a canary hit. The threshold was fixed before the run. **Flagged by min-hits 1:** 434,617. **Removed by the gate:** 19,024. **Below the gate (kept, logged with id and coverage):** 415,593; 100 of them are drawn by `sft/below_gate_sample.py` for reading (TSAI's guard: more than 3 real copies in 100 goes back to TSAI before the data is used).
- No benchmark item text is in this file or in the run records: only set names, counts, document ids, benchmark item ids, offsets and sha256 values.

## 1. Result per set

| Set | Run on | Rows in | Flagged | Canary | Removed | Rows kept | Clean file sha256 |
|---|---|---:|---:|---:|---:|---:|---|
| `sft-code-commitpackft` | full set | 683,465 | 1,007 | 0 | 33 (0.00%) | 683,432 | `0f6b65b69b05…`, `c0ab631a0d0a…`, `6c1f3b4d9e32…`, `a5cfc0d3e920…`, `ddeff1cce617…`, `f2d85ad20253…`, `a972805462b3…`, `c835c2bf3871…`, `759fe2b38037…`, `1704fd6d2d7a…`, `ff63c77d24b1…`, `2bfa903321a2…`, `474ea28fa884…`, `f13c00bbd8b6…`, `23d5b24447a9…`, `e084bd8a99b4…`, `eeca4384d015…`, `9e6864e557c3…`, `33da9f02f6e5…`, `972e838736a7…`, `8c536b97a06b…`, `2d6c4a927370…`, `1c786d03823d…`, `1b36e8cbba39…`, `f600ce1c1f6e…`, `e9e2cb03899a…`, `f0f3873d783a…`, `7480d3ee1a7a…`, `93e44716daac…`, `bbc9ba09b076…`, `b7289bf77e04…`, `6403f4954dd4…`, `5bced3cfd16b…`, `193cd1056822…`, `23422eb9b3e2…`, `cd81e5869bb9…`, `b2e9548fe5ea…`, `19547d0f2b8b…`, `7263a892fb69…`, `5b2f5de6c9a1…`, `c5b6724ef0c9…`, `4fcac9e266a8…`, `224c21d27d99…`, `f3d8ef50e967…`, `3bfa334aaa6d…`, `f033aafd0b9b…`, `25914a13d4c1…`, `200629cbe1b6…`, `eaf6b63b65a5…`, `4ccf781501df…`, `a0114f2f5582…`, `e5c995f3182d…`, `92d78063cb5f…`, `5d67d06d1d32…`, `31048ffc6eca…`, `a3089e8b5c7a…`, `92af64de9e87…`, `d13baa8bc9f5…`, `455c5e4a3f2d…`, `db1e607107fd…`, `bb2badb84db6…`, `d7e464a0e399…`, `167828eccdb2…`, `867239868d29…`, `90bcbafbd793…`, `370e4b394181…`, `899dd757f1e3…`, `503e5df24d79…`, `c6d29a585631…`, `e7ed73afc924…`, `606a22df3d6d…`, `47e2d842e0ce…`, `fc5eab862eeb…`, `bc12ef9d7cb4…`, `2f0a31eea6f2…`, `e24f63abfef3…`, `cc268fbb9121…`, `792509ce060d…`, `5de97c2c6d04…`, `e56ff4e8dde6…`, `f69e40e8e71e…`, `ab5334414302…`, `0199728565c0…`, `d27989261380…`, `96eee3b4a895…`, `e819c3048928…`, `3014efbf4254…`, `c702064448b1…`, `ada99646f389…`, `9265eee70957…`, `54fb701b8a41…`, `f82f718a58c4…`, `2e1bf58324dd…`, `0e958d03e48f…`, `fdc2a692a6c7…`, `ab3b74579d16…`, `6f9e934930c1…`, `468401480c75…`, `a1321a4e0dbf…`, `d1eff7915f8d…`, `7397599129c2…`, `2823f04f49b0…`, `cfbdfec59fb8…`, `bdbc7243a2bf…`, `d8389168613b…`, `8d8ded0bcb61…`, `ab3630923ca2…`, `c42a2fe026ad…`, `b8efd302adb8…`, `663ef6d6f8ef…`, `f34c191c8c3d…`, `0605a43894ce…`, `ef70a40dabec…`, `3f6777a1e7bf…`, `7e9ff294afdc…`, `39649d061bd2…`, `74d25a4c020c…`, `601099a07a92…`, `198af62a27f1…`, `eb591fcca408…`, `88b5c5c23a4c…`, `9f92c19bb2dd…`, `cbd019a44095…`, `2116e0c49adc…`, `ce9bb531aa09…`, `8c617d8f6cc3…`, `2e925ce3543b…`, `fa922e4a3380…`, `c6aa33a3f9c4…`, `32257dabf85d…`, `3c524a7fe4c0…`, `08c58b9015bd…`, `53c350efa4b4…`, `54fe9be675ef…`, `c6863055d00a…`, `5c60caea433f…`, `6529b000030b…`, `ab2b328df2a4…`, `a2aa73c78d0a…`, `1964fca0b901…`, `de9777f3c89f…`, `7ac359a36655…`, `26000337b7fc…`, `486078c3e3aa…`, `0f834658f073…`, `7c707e7f3b9e…`, `cd28e24725a9…`, `13429189cb70…`, `57f7ea55306d…`, `d9bd944cae94…`, `d8b5c5e7d124…`, `d4841999edad…`, `5410bee92869…`, `c2ec5e89e8f4…`, `fa981853a9f2…`, `20af1f33e772…`, `6b9d53e10bf2…`, `77eafeae3b02…`, `ce4ee095a0f4…`, `950943b569fe…`, `d1b16aaa070b…`, `b90db74fd240…`, `d1164d80169f…`, `c9eefc45f2c0…`, `fa28e58c6787…`, `746168aa48f0…`, `fb5e8c7288cc…`, `a234e057a5d3…`, `1d512da86f7b…`, `5ba37d31235a…`, `3f57f049ed32…`, `fe7e9787cd24…`, `4827b83ade81…`, `b9dbd0570113…`, `2ef3e4de038f…`, `f018720bc24e…`, `75172edd869b…`, `a7ba80fc4e1e…`, `f161c3a9dd63…`, `833596862b16…`, `878cbe113665…`, `bbaf0c308b44…`, `1cc2463edc6c…`, `50c193286ee0…`, `58500ab9f67d…`, `d44180252913…`, `0f0aca004eaf…`, `469ec8786a6c…`, `59bf3edc68b8…`, `e9d29e2f4c95…`, `08bbb2595926…`, `55fe40769e54…`, `5c175bf8080a…`, `3da63cf12aff…`, `0a618b85130a…`, `3756c096beb0…`, `68d60c64fee2…`, `086f62edc849…`, `4e9e87ec227f…`, `ef296ae1dcce…`, `cd96bcebd5c7…`, `c00ba643b8b1…`, `f3adf2d28360…`, `78176d2a8de4…`, `856a3dd4fada…`, `b1d45c2a3173…`, `4a2e2edcf6a0…`, `f29b2ad7d826…`, `4faa97908d23…`, `d574486aa4d9…`, `838c77b3083d…`, `6a5dc1749006…`, `fbe3f309341a…`, `748b7b2be8a9…`, `440c7960392c…`, `e5813a8b9aa2…`, `ee85cdc0da79…`, `29ec4fa1810e…`, `27add7196549…`, `fc890af103c3…`, `0d8451151d41…`, `866ba569a55f…`, `1a94e6636c01…`, `e6cbdb3c7150…`, `6afe3ca9ecc4…`, `9aa284f27f50…`, `ecf24c69d593…`, `530d2fe20982…`, `1d93efa02c6f…`, `8e7d2de18799…`, `93ecd6949ece…`, `9e86be835b5a…`, `d34afd2ba3d7…`, `4f0bd1e415ed…`, `628fa755aacf…`, `ed441c995b7f…`, `2c22525b7dec…`, `224d8a9ec45f…`, `fad31309687b…`, `dc07c0f8d9e8…`, `e46a0c4d301f…`, `f19adab651bd…`, `eff332bd9f2f…`, `54b0c439b823…`, `045da7751b93…`, `1d8992baaf20…`, `edba64af4396…`, `ad01854c6e1a…`, `c8d4a31405d9…`, `611cefc0777f…`, `324be4caf6c1…`, `77d8a5947302…`, `ee1af6fe5ffd…`, `ddffe3339bc9…`, `012e669a6646…`, `22ff06ff4762…`, `45d485c56636…`, `e395af1f7cfd…`, `8244476dede6…`, `f91ce37adace…`, `d4473023b607…`, `c8920a8713c7…`, `8978c95a5222…`, `d6dc4e936eff…`, `bd9c0f8f5c53…`, `8875e4925ada…`, `364e395b9a31…`, `2d934a43c547…`, `86568c0eece0…`, `233a5ef7aaad…`, `e7b6781db505…`, `22c2c4e38042…`, `b7754e3030ed…`, `8633ea7ef86c…`, `e471de4abc27…`, `38bd8bf60acd…`, `b3e4c0030e70…` |
| `sft-code-nemotron-cascade-swe` | full set | 42,502 | 3,062 | 0 | 388 (0.91%) | 42,114 | `4837cd697d32…`, `be6cccdc92b6…`, `bbf60fd1967c…`, `c415392f0157…`, `acf5a914891b…` |
| `sft-code-nemotron-cuda` | full set | 2,273 | 2 | 0 | 0 (0.00%) | 2,273 | `a1510e4cd669…` |
| `sft-code-nemotron-opencode` | full set | 67,086 | 333 | 0 | 0 (0.00%) | 67,086 | `f199e01ab57e…`, `a4fde85ca5b3…`, `a4237a852a0f…`, `14a55f5b32c6…`, `f5b7ba091f7d…`, `8ecd0529c3dc…`, `48f1d8edc455…`, `dac3f0d1f5e3…`, `079672017395…`, `c012434addd2…`, `d6bc1a5ef795…`, `7fcbdfaacc0e…`, `0a95ac019c14…`, `049188c4b5ad…`, `e69f30651e4a…`, `c7e35dc81fce…`, `d89c6666fa5c…`, `d51c415a6240…`, `780a321855b4…`, `860ae3a0df4a…`, `f402b34105e6…` |
| `sft-code-nemotron-terminal` | full set | 31,928 | 10,096 | 0 | 789 (2.47%) | 31,139 | `7810c23932e3…`, `08371efbce0f…`, `bfb599e537df…`, `9d63e22ea93e…`, `9e3a2cf99e2b…`, `385bbab500a3…`, `a391bbd22adf…`, `6edff6413a68…` |
| `sft-code-swe-rebench-openhands` | full set | 27,516 | 4,870 | 0 | 411 (1.49%) | 27,105 | `f2732e29912c…`, `cb9709c8d7e4…`, `cb972b871b8f…`, `47ee134d7515…`, `9a2319d441e2…`, `7619b283f928…`, `3c8ee7cb959d…`, `9dcc1b8315e0…`, `4b475eddf285…`, `1fcdd862ae18…`, `fcb50c8da432…`, `a809844ca8a9…`, `b0117e770b7a…`, `6fe27ffe580b…`, `1caf2123893e…`, `06a09413be01…`, `f18b7c51cba6…`, `e8eff472f18c…`, `da12a04728a0…`, `2dfbf9af942c…`, `56af59f29350…`, `00d361a56b1f…` |
| `sft-code-swe-zero-openhands` | full set | 317,039 | 22,191 | 0 | 2,459 (0.78%) | 314,580 | `d183b7f1ad80…`, `2193a061d450…`, `65db0cc66faa…`, `b5e935cb36b7…`, `210b7de7cee0…`, `78f425e0a912…`, `f3e9937be669…`, `f232da869f71…`, `27e4fa676908…`, `85c88633082e…`, `7baecf33452d…`, `0b92d35de686…`, `e68f5ae5c1e3…`, `3b9904d07a0c…`, `c66a94c4c005…`, `c3645c2016c9…`, `780e5047a6a9…`, `68120ca6daea…`, `d7991feaf1e0…`, `5eee5d3520ff…`, `cb3b95ecfc25…`, `ff605c1e5219…`, `1b0094a7e084…`, `560a0e0e7315…`, `455e9bc9f007…`, `aa88ee5742ad…`, `6165d89469c9…`, `f67df4a9805c…`, `3352c6dddf41…`, `dd7da3bf1015…`, `44b2db810d2d…`, `93c8c659f035…`, `9b4da12c9ca7…`, `831d0e970efb…`, `0837295ef827…`, `ffad9033faa0…`, `d9041099a8a8…`, `5cf7b975ed25…`, `806ecded7588…`, `276ecec5ac96…`, `f6a51b6b52a3…`, `5d221d7c892d…`, `652f69b9d68f…`, `2dd22d034025…`, `c565ac47900c…`, `17f88ff89e47…`, `bcf608177641…`, `52c6b4a98115…`, `a7a80d9b43aa…`, `7523e41c1695…`, `6ccd9d66ba06…`, `01d01cdd0959…`, `dbfc638c9089…`, `93e484eef94b…`, `bf9f74759ba1…`, `c3fc7ef75e55…`, `3187e574fc96…`, `9b34f26a7f71…`, `381051e4f76e…`, `f2dfc5f7e49c…`, `d6f1e7d13f12…`, `2a07ea737924…`, `c0503f87e208…`, `1181b7888a47…`, `d30f6491a92c…`, `30e03de18a24…`, `69546305a8e5…`, `45cf4c0193cf…`, `9d640fc4771a…`, `70d5f13ef11a…`, `77893784bbbf…`, `6562287a09bb…`, `86ec31f8b220…`, `2e53c54a51f6…`, `b91ae066dee3…`, `806b92519f47…`, `d8814461034c…`, `004b026d69b6…`, `a3f65b4148dd…`, `52d798b9bcdf…`, `f8b0a1aab1cb…`, `1bbda1be0f45…`, `a3c4941897b1…`, `7f8fb5c870bc…`, `932bec529f20…`, `1cb54ba8305c…`, `5777d9841ec6…`, `6a29fccfef48…`, `0576f38f34b6…`, `18746e46304a…`, `1825054f8809…`, `723fde121307…`, `e91391d86663…`, `cdca5aba207c…`, `cbf8b3964b3e…`, `5cfe7f61fe51…`, `9e364ad60258…`, `7d59d14d5f4e…`, `f5eddc14d27a…`, `26a0acaf3ef1…`, `eacb6c4f3416…`, `c76fcad9e960…`, `9de2ed437dcf…`, `83a592d97bf5…`, `f2b52c6f047c…`, `9ff793060db5…`, `a649cb103ffe…`, `09442ff356ce…`, `a716e1169205…`, `01a4842df25f…`, `456e04330010…`, `abb6a2b5893e…`, `7f1655d20500…`, `643ed325b87b…`, `22d7b54224c3…`, `0b68457b1eb8…`, `9caa2360a021…`, `e3f81e83f152…`, `f95003872fb9…`, `9717964e3dac…`, `adac20d234cf…`, `c0ddc55e2adf…`, `0aab60899266…`, `7d09a7e0517d…`, `23ca9699a73e…`, `3cdd9d06f7d8…`, `f2199b8f5067…`, `2df86de044e9…`, `050b5d188111…`, `748fb8548174…`, `4da7e3e51613…`, `3dc068f199e6…`, `3c9818ef976c…`, `f0983439254c…`, `2020bf5ddb09…`, `1620d2a521c6…`, `93202b23f22e…` |
| `sft-indic-aya-collection` | full set | 498,705 | 2 | 0 | 0 (0.00%) | 498,705 | `ef24b5e2b63a…`, `308703c23439…`, `4f6cc3aef555…`, `c4bc9266201b…`, `0a38c53bd133…`, `de8057d501c7…`, `5a064175aaaa…`, `19b606be3428…`, `0371f22f9d22…`, `9e24f61c41c8…`, `fcaf62c3b103…`, `7e2baf1ce60f…` |
| `sft-indic-aya-dataset` | full set | 41,261 | 108 | 0 | 62 (0.15%) | 41,199 | `465f5ba65630…` |
| `sft-indic-indic-align-dolly-t` | full set | 10,541 | 0 | 0 | 0 (0.00%) | 10,541 | `3af21a7c294c…` |
| `sft-indic-indic-align-oasst-t` | full set | 19,909 | 9 | 0 | 3 (0.02%) | 19,906 | `31675691acfa…` |
| `sft-math-nemotron-math-v2` | full set | 7,079,896 | 133,477 | 0 | 2,247 (0.03%) | 7,077,649 | `a6bb44f148a2…`, `187c5fbdad74…`, `875ceb2b5980…`, `cf483602d4df…`, `abf4f0f5f1dd…`, `3432756d4f5f…`, `669b946bd1b9…`, `f12109f1ce2b…`, `a865a32416a8…`, `3a00f589582c…`, `dd400069b6fa…`, `5c2d58dd7d4c…`, `38024bf18189…`, `54f75b97e20d…`, `5545abe5f7c5…`, `272e7dfd7b2d…`, `e3b603168ebd…`, `4c5535c348c3…`, `bb95f03de35a…`, `7e59c7eb4b4d…`, `561aeaf1fcd9…`, `3ff4155591b5…`, `0706901eb14e…`, `60eb07128877…`, `1909c543cf6c…`, `17eb5be4dbeb…`, `9809868a9e9c…`, `4c400f068f6a…`, `c2d3b7794aec…`, `e3baee8f68cc…`, `3057f2b5fb09…`, `4337c0e2c5d5…`, `c4f9099d7886…`, `295382392ba1…`, `b2a1ce0c4a3a…`, `ce00144d8ad3…`, `d6ec4dd09e4c…`, `3b2cc13ef097…`, `1a9af05ea109…`, `89ecd43401f2…`, `bc39bed963c7…`, `263a82b14a59…`, `6bddd58ca866…`, `570c0c064737…`, `02a36b1da786…`, `b725dfb16949…`, `f09628b818bf…`, `3c64cdd56e68…`, `43b9ac889f1a…`, `16e6a2d2e1b7…`, `757c3b4f8b72…`, `1b48e94a5b89…`, `07e9b4f5a609…`, `f4d08e5960e6…`, `d203ffe88589…`, `d124759b9653…`, `dd778508c20a…`, `77f022ec50a8…`, `bab57fd6bfd6…`, `bc76fbc760f4…`, `d6cf48afbfa3…`, `d6bce5e12018…`, `b3ef47ae54a7…`, `f4b1553b6b4a…`, `a0dd87171a4a…`, `a7095cef65eb…`, `62c399cbb86f…`, `d36203e65c0a…`, `84d5c8f2e447…`, `d58fcc615cff…`, `b0a05fc3ef6e…`, `5b6a03bdfc6d…`, `073fbfd0c998…`, `caa3181ddbbc…`, `9d6af4f334e4…`, `1477bb3b0916…`, `11095e932453…`, `e967a973d6b9…`, `d1a58092560a…`, `a9a07578474a…`, `ef3cbdaf58f5…`, `0672cb86879e…`, `6bbaedf4776e…`, `5c626fabd7e2…`, `832dbb710970…`, `85bf80cdd724…`, `6856e6de2854…`, `92473d08a0fe…`, `8b5580036511…`, `9379c8093c5b…`, `4ff9e520b638…`, `065d2152beeb…`, `7fe5e9b20c9b…`, `111aee4d56a9…`, `f8043a6b099d…`, `4d8d254f26e5…`, `f7e488ea7171…`, `47ea14c08e7f…`, `d118ba635307…`, `6f56f7859948…`, `8b4dfbcd4a76…`, `067cd98223dd…`, `924dbeacefb4…`, `8b16cf5e2cb2…`, `d8a14a7e6c42…`, `b52f9c7d65a2…`, `63d4dd0c72c1…`, `522fd5d1ede8…`, `e11e91f7890f…`, `106a23b20529…`, `b45cd7ff8311…`, `d5988b1246dd…`, `ce671d6ba168…`, `aaa7448d6450…`, `f688952329c3…`, `ab97f5d7e222…`, `ca9636b66509…`, `f37db26b2140…`, `3d1b8e2bbc7d…`, `d42f3a0d0abb…`, `f5a2436339f3…`, `273922098373…`, `e8ad059f533f…`, `e74566a7fdcb…`, `223fd31e981f…`, `6bc235d3ad23…`, `d54995ecc918…`, `affd06f4cd28…`, `0d906249f202…`, `8cbaedcb5d16…`, `b01457c6c3be…`, `4421455e14db…`, `e44a57a58547…`, `525dd3e25628…`, `e6e8a0b2a6a4…`, `41b754d7c47a…`, `31173e156193…`, `c94d18e5b019…`, `aeafad595496…`, `61bb8f34b010…`, `9aedad6bd369…`, `41406a91ad68…`, `b64a0146ced2…`, `e9fb2e6b76b0…`, `f0d7ad9d5f65…`, `ea8d565f7814…`, `13f9ef45f3aa…`, `f4a2059d44c3…`, `91229325c56d…`, `c003c3f41a84…`, `d8225b2cfdfa…`, `94e35380cd74…`, `d2f995a62e25…`, `ea7f894b0b9d…`, `5482fc594535…`, `289347cb6caa…`, `fed146004330…`, `fb937ad5f991…`, `8458cc93f6c6…`, `06cf6723849c…`, `90fe00e37c1f…`, `a6378c124e9e…`, `87a376212e32…`, `842f600bf925…`, `e2986badefac…`, `990f9dda89b6…`, `d1b909757947…`, `a1d5529a5e4c…`, `37b3f027338d…`, `79ff741823df…`, `3c2f5081b61d…`, `e83b12229da5…`, `2c510a65a203…`, `d50fe36c4d9c…`, `b7cddb3b05d2…`, `4aa269986ef2…`, `dd1e8db74d4c…`, `563bb7bea934…`, `f2faa6a4223e…`, `3c85d8cf7b1a…`, `2a5ccccb411a…`, `7501f399885f…`, `2ffad3f3f4b4…`, `7065fafdca2c…`, `f8432dd5fc7a…`, `a54d6531af36…`, `cf862856ffed…`, `01ea8e88d53a…`, `d6233417dbfc…`, `1fe792a220d7…`, `cdac0a9485d5…`, `22fcdd66bdde…`, `073ebf3a7d8a…`, `ebe9b9225172…`, `334a92360730…`, `bc92c6c4f962…`, `3741fdaf12c2…`, `e2de2181d24c…`, `ee738fb512dd…`, `db4c10b974a3…`, `5a2b51e4e5d5…`, `c1479f7d6be7…`, `81f1ba9ea07c…`, `d837bf13d10a…`, `6f65db7e1bb8…`, `405beae9cb2a…`, `8798e6b81b8c…`, `b6b30694c42e…`, `88b7a7588cdb…`, `54a423291d2e…`, `bf3c4191ddad…`, `22b8a90dfcb4…`, `948979b04c85…`, `7d9fcabd8d3a…`, `35c948305875…`, `de447acc051a…`, `bd77e7ddb2dc…`, `18726b469ea6…`, `acf93ecf6c86…`, `c7b0a1c6d22d…`, `c7486515e733…`, `ce84375bf528…`, `487a4ccaddee…`, `5431582f4801…`, `dea709a100a5…`, `d51e22cb4241…`, `18abefe0e7e7…`, `47b2ea3e1b88…`, `1e58249b5562…`, `4556a36a92c1…`, `37a367b1a401…`, `9e74aef81d3e…`, `14fedf1c058f…`, `0cc6db33091a…`, `09a5c25fb66b…`, `48ba2f3f03d0…`, `ce0699b59f52…`, `b9b9404cf3fe…`, `363febb551f7…`, `a137527a8ac8…`, `6419b9e4abf2…`, `33923242a7ca…`, `5c8cd2b746e0…`, `44f3c3a5c880…`, `a26bc2cb429c…`, `97a13afdfe31…`, `d9d563dba311…`, `b90f6401e9a6…`, `9450ca7a5b77…`, `b3d74fc2c69f…`, `5bed4dbc0a72…`, `b2eaa0406d69…`, `c2a5764f3a20…`, `f1878d015fe6…`, `4254fc3499d7…`, `f46eb5b4546a…`, `9b87e485d4ce…`, `715d31a22e14…`, `dd1922467bd3…`, `d3a5e275a994…`, `4c34ddec0b9f…`, `98c1ab0cf2a4…`, `b73ffaddfd21…`, `0ba4e3524b7f…`, `2ccb9a39f104…`, `1358d98233d2…`, `625fb2d64386…`, `2df8b1a51464…`, `cf829a4f1b6c…`, `0d9678fd93b0…`, `df901bde73d3…`, `7240c5b406e0…`, `95abfa1d4616…`, `61398a35cec4…`, `19e9efb7a401…`, `cd6cfc553f8a…`, `3d0ab6b21bae…`, `ed897d3b043e…`, `c86de033d55f…`, `6c8d5434e611…`, `9e5a372d6636…`, `279609ef25be…`, `0550ffbe6e4c…`, `c4ab5636c307…`, `a6d66c18b8a6…`, `2b9200e9cbab…`, `309112164aa8…`, `caadec35cca3…`, `a36c83c27d51…`, `de5cc16218ff…`, `0d101dba74a1…`, `eb4adf8902b1…`, `20e900aaf894…`, `48f1d62e906a…`, `b16ad708bf9f…`, `310fea830092…`, `fa4b80c6f61c…`, `daccc0c65330…`, `7e6464810abe…`, `bb9a14d34052…`, `012ce66b52a8…`, `4e5135e02bd7…`, `5469319317a1…`, `88c647bf3c86…`, `71c65d149c08…`, `ddda69e87e35…`, `ab8965aeb3e6…`, `88922bf67520…`, `f3a93a666924…`, `8bcccc503cf4…`, `2fe292647a74…`, `a95b16c2d7ed…`, `00e5f20b3e1f…`, `9a15a7db40ec…`, `853ece56597b…`, `23075e833459…`, `873ac7c263e6…`, `e60e93e5e794…`, `bdfca4d8491b…`, `ebc4eea7fe3d…`, `dd5875230271…`, `6252f6460417…`, `1cfb44145fa5…`, `76f90c9f74e6…`, `818ae320bf1f…`, `d5d5544980e8…`, `dc77fb8b476d…`, `0f8664ea0eb4…`, `d63d99368150…`, `5b6059d5be12…`, `75fbc01cbdf8…`, `9eba986af232…`, `89eccd957b53…`, `db2b17d0b98e…`, `6b82739adb4f…`, `306b5b1fe8b7…`, `f377a7604b83…`, `beb873adc41f…`, `768ced226a31…`, `0aba67391ff4…`, `06e8f9ca4d7c…`, `90515f46c859…`, `436817bd21fc…`, `e8d235532e10…`, `60c66375be41…`, `a5cef5f0407b…`, `580189d2f61e…`, `56a5deb3f639…`, `addb022fc904…`, `77f2434e46e8…`, `3bcbb0111c49…`, `0437317d80ae…`, `26239cf0b655…`, `967e43348b4a…`, `8491ee1e40bc…`, `c72f64df978b…`, `462ab3a69f82…`, `19a82d6fc650…`, `08eaf725cc0b…`, `688ddee1a2a1…`, `12d7f822b2c7…`, `eb0220ee197e…`, `18a3ef8e894f…`, `3d6a3b8a1c89…`, `e73be13120ff…`, `003821baacc7…`, `dcf11c64c1dd…`, `4b7cd5b2f1c7…`, `ca43ba9e0470…`, `c103865ad07c…`, `d8d4507b2926…`, `d5d67acb1938…`, `0faf21584632…`, `c81b1e9cf6b9…`, `e8d35cb42c9b…`, `514aefbfb798…`, `90d87fbb35a6…`, `14f9507b09ec…`, `af2e8c938813…`, `026f99e5f8dd…`, `779025e30e40…`, `0335cbef55a3…`, `42273a317906…`, `49ea6191a6a7…`, `d321d57b0f07…`, `44fdac0fbcac…`, `ab891cf3ec4f…`, `86926ada237f…`, `da2892bcf113…`, `4927f5dc50df…`, `5c42362329dc…`, `8e12db83d89f…`, `511e53a096f7…`, `44d3e6e82849…`, `a316ae730661…`, `ce5f1ab69442…`, `6b032c56513e…`, `ecae0a3bb20c…`, `c4528edde0c7…`, `1d36932af817…`, `01e89ffeef0e…`, `02f34921262e…`, `70572b588473…`, `29444a6ae13c…`, `1b234f4f7c24…`, `46cf196317d3…`, `cf46affca8d8…`, `46e22b7b935c…`, `d66e9425f883…`, `0b75c5a242e2…`, `e30a898a3d0f…`, `0a74c67d2f08…`, `9339541a33b1…`, `d6476a3dca9a…`, `1cfcc9d5d67a…`, `1efdc8280264…`, `fd4482059eea…`, `88f77a476529…`, `7b04c28f300d…`, `5bcb4acc1a42…`, `b44d5ee06113…`, `0b15f980bb47…`, `4bb5405ac2b7…`, `a0109f310e85…`, `1b660ac4c292…`, `358cf3a50434…`, `7f63b646e2b5…`, `d2cdb9906a6a…`, `d043ba571ecd…`, `21a0b1b299a2…`, `da9c2b284d82…`, `10dc8632b700…`, `54ca4225f2f4…`, `3f24bd923476…`, `1243c29cdbbf…`, `e51d7ebfceb8…`, `9f42a70d9c8c…`, `ad617fc8413f…`, `106247c4a908…`, `6ddb9d115e69…`, `eb1ecc498407…`, `b2d33c7bde74…`, `08c76a7af602…`, `b318485ca153…`, `df8bbe32ef5b…`, `28750172b3ae…`, `b24d3c0360b7…`, `2db6fc783340…`, `f77b4169d9d5…`, `ce06e3c2447d…`, `85ef8620806f…`, `284ed508f0cb…`, `a68193cf1668…`, `019f7c052a78…`, `7e8ac8410313…`, `48a4a159afb9…`, `65cb9be9e5e8…`, `99185341951f…`, `db2d07283e39…`, `f68a1ca790ae…`, `9f02827902fe…`, `2395a53a59f0…`, `ca64ed900913…`, `7622a1379061…`, `ca6dcbb7e96f…`, `23dfd2232c83…`, `772db7917e9f…`, `c9153ae2cbc0…`, `c1b9afbdcfbd…`, `959182ca1785…`, `b37ac4f33019…`, `8e89809d47a9…`, `796dfe05836f…`, `ba2a272c8225…`, `6f4cd32f780a…`, `9a9b80dcf0ce…`, `f836956323be…`, `e652666005f1…`, `63a91ee1e37c…`, `3a92fa1bdd26…`, `e95ecfe5de55…`, `5f9928c06aa8…` |
| `sft-math-nemotron-proofs` | full set | 920,831 | 16,543 | 0 | 125 (0.01%) | 920,706 | `dd82a8577038…`, `7332d587f796…`, `e045acce7f9f…`, `0b96e07a8cf0…`, `5277139219bb…`, `618356941cd0…`, `434595234914…`, `1ada410872c6…`, `538bf4c98abc…`, `87823c65e352…`, `8c4815937fae…`, `88639780fce2…`, `3113b158e57f…`, `4abb1418c1d7…`, `381edff40a07…`, `786e607c1be3…`, `54a72a3921bd…`, `6e1496b0db38…`, `de1546e37bf1…`, `d88fac5faf9c…`, `f2420fba7523…`, `6532a4761729…`, `6261c3650365…`, `c90823152008…`, `31a52322e287…`, `e6a282d6e9d8…`, `82d7255a7103…`, `f2d33bf64496…`, `26d6f1eb2457…`, `ed85c323a08c…`, `7e94a4081665…`, `a62a031cede3…`, `d1cae7d0e53b…`, `168b8757cd02…`, `0cc634baa66a…`, `9a9dad70271f…`, `ce96ee6cca15…`, `379fc007ca21…`, `5f68f515de47…`, `857bd90f4155…`, `81b5200781e6…`, `90d418b07b62…`, `4ad892e62161…`, `d2a56a32da8b…`, `35a5c6ff036f…`, `4d1a33e64637…`, `8fd98c11a43e…`, `ed2a2c1084b7…`, `4b69abd290e7…`, `be90ba40ef0f…`, `837966cc5eb8…`, `b1d4d7134381…`, `18b92a34351e…`, `e567b138f311…`, `d2da38203d9c…`, `2758ea73eec1…`, `41a8814bb519…`, `a106ec2f2fc2…`, `5e1f33f7068e…`, `fe257b57db77…`, `c6ec4772e039…`, `834f81dffa5b…`, `390f8f8a289a…`, `0f4074501201…`, `238214d8bd2a…`, `f6ac5a91dd8a…`, `b4cef45b0dc9…`, `095e63af901e…`, `ad8313f45ad0…`, `aa6c5bf73fd0…`, `c8ffb28ebb7a…`, `bddb0af78573…`, `51397a1e8337…`, `05c723f8f0e8…`, `60cc1a95465a…`, `0cf7058166de…`, `73ca4ec38b04…`, `a426f82a51ee…`, `c4bff957a2cc…`, `9ce490c9c1d5…`, `4cbe0b314f12…`, `c860dfe33929…`, `661ef7867f96…`, `31f0d03c1cf9…`, `da8a2b47d7b5…`, `cca1e67f1f13…`, `1a129defd926…`, `537cb561ccb7…`, `ef5360f94275…`, `bd68239f8401…`, `4d1ad49ee6c5…`, `f12dfb4582c1…`, `76bdff3228b3…`, `5721cdbc1b6b…`, `22d47379c334…` |
| `sft-math-nemotron-sft-math-v4` | full set | 542,117 | 13,691 | 0 | 220 (0.04%) | 541,897 | `2a0da25115ea…`, `215ceb29e326…`, `e03de844d215…`, `b79f020ed9ad…`, `d3221af20d62…`, `3a66c2b4770c…`, `87bd45f03b48…`, `b7d5aeeaf4f1…`, `d6c0ffe8f115…`, `199d93703821…`, `6f4fecf489d6…`, `36826a51108a…`, `0fc89e67d736…`, `b8e52d1833b5…`, `1b613bbac685…`, `bf4f9d49b197…`, `f4e9d8163563…`, `2472d609bec5…`, `054c383a3b7e…`, `8edb0ff476ca…`, `42f40718b16e…`, `6c6ea1ec2ccc…`, `75fee2b47baf…`, `1d61dec7766f…`, `68bf48b40872…`, `9dad5806bb13…`, `ede87bec83a2…`, `605263079b35…`, `27759355b1df…`, `970b0c17b073…`, `8b84f4acb0dc…`, `906d57ed69de…`, `ac61630989e9…`, `58930f079273…`, `30957af801d4…`, `279bc75b17e4…`, `f3a857a7a2bc…`, `ead0e16597f6…`, `7927b697ba24…`, `b2a062e8bc8e…`, `0fa5dd67fe4e…`, `54b45321ef64…`, `35cac2ab279e…`, `ee59c0e270e5…`, `d49bf7112483…`, `50d31916d7e9…`, `60d3b5242fe1…`, `17948fb1dbb8…`, `df69b8131945…`, `019f99f55927…`, `afa237fe856b…`, `aa046d969b6f…`, `4ebb00f31c9e…`, `5df496d50a8b…`, `2ef1a5dbf71e…`, `8b24dfcd766b…`, `b02dd5d1fdce…`, `8603cf598e54…`, `4b4071f8d853…`, `770bc4191998…`, `a5dd4f6b6861…`, `0b8c1dd20f70…`, `973089f2ad1b…`, `4b7ecaba437a…`, `190fe542d1a1…`, `24e8d2b9c987…`, `f1306eabda4a…`, `82c73b9a6746…`, `68b1bd0ba0b2…`, `93317c900e81…` |
| `sft-math-openr1-math-raw` | full set | 321,100 | 12,463 | 0 | 355 (0.11%) | 320,745 | `403e59b619aa…`, `487ffec5317a…`, `fc49f9c0572b…`, `97feec8ef074…`, `e031e3124308…`, `5cba7aa13c96…`, `f257c57b895b…`, `1083d15edecd…`, `12241f59c006…`, `efacdcd57e91…`, `03071429b07d…`, `c26a9250f08a…`, `54879ad51158…`, `6c0519db2c0b…`, `b22924a46ceb…`, `aafff2efed21…`, `f444849da95d…`, `9581c7206c18…`, `ce54a22131e0…`, `ac38fea372f5…`, `2fc3f2d3b7f9…`, `7b109e8d4541…`, `64f4371794ad…`, `57a2d9ce5215…`, `a8fb5dbfdc75…`, `970663d944cf…`, `0beb92136a05…`, `c3dcc79901cb…`, `784fbb182db9…`, `87ed7787f526…`, `81b9a81a3fc4…`, `39b15cbbdc63…`, `42ac671852b9…`, `e65748458703…`, `de4a6e92cfeb…`, `5fd535617198…`, `611b1b4080ca…`, `571588842865…`, `1cde23503098…` |
| `sft-math-openr1-math` | full set | 224,882 | 8,843 | 0 | 270 (0.12%) | 224,612 | `6d364c3e7653…`, `acf27d8955b2…`, `6cdf3f704f69…`, `8c648854be2c…`, `efdbc78f9bd8…`, `6d24d194493c…`, `ff6e58e4644a…`, `3fb0a31e0129…`, `b8c966a3344d…`, `773f54a2f573…`, `f420be11b614…`, `a3eed8a670dc…`, `52f509b6f179…`, `8f5b5d6d1144…`, `7a1b04a9cece…`, `ee11da8b015e…`, `beee2347311a…`, `79bfa3781121…`, `a92872c4bb05…`, `cdef8036a6f6…` |
| `sft-rl-math-openmathreasoning` | full set | 3,200,855 | 186,797 | 0 | 10,976 (0.34%) | 3,189,879 | `77ba310262d2…`, `ed34d743871c…`, `6786f10ca96b…`, `093a5c556814…`, `268709e785a6…`, `60f2b33ef250…`, `15f69f391292…`, `7868feadc47e…`, `d23a228569b2…`, `6c227483d39f…`, `80d972b88095…`, `1ea6491f4d4c…`, `0f64cd98d959…`, `5b03d845f3ed…`, `200de69aa276…`, `6a2bac6b3e1c…`, `657db38fdc9e…`, `84479431932b…`, `531092e8053a…`, `3fc5b582192d…`, `afe6ff57884d…`, `b5e21d7d1458…`, `2534470eb62d…`, `6446d71f8655…`, `a65432d12824…`, `0936a97f6c6a…`, `8d1b8d6a980e…`, `e388ffc09436…`, `15f0d76290a2…`, `b01fa194f0ea…`, `48de9db87df9…`, `750ac17da66f…`, `075ebec742b7…`, `5933282a8631…`, `3dd0b74cd4ff…`, `7c3cb24f1f15…`, `d841bba1e94b…`, `39ceb5f0dd24…`, `3fe6eb5180ec…`, `9954c8f64c71…`, `337bcb7a82af…`, `04efe08b91b4…`, `9d33332f2eb2…`, `a6b8d9ed2521…`, `36827551d739…`, `309e9d9affd9…`, `e35bf4865e12…`, `4caca00c4af1…`, `90631688b064…`, `a262e3f141f1…`, `b759b38705f7…`, `2cbf91029953…`, `d8b335f2e40e…`, `f0e53599b8d6…`, `1d9eaf05251f…`, `e6709dfdc1a7…`, `1505654bd12c…`, `4e833cc289a5…`, `b0d327f63475…`, `220e128272fc…`, `67a1850911d9…`, `ff0504663b53…`, `41bfeb2fdf73…`, `e34a82d22d65…`, `e2f15e679624…`, `e2893438b3a0…`, `e3755cbad0f8…`, `a381c71545b4…`, `bf9fa43213a1…`, `4522d9f3f21e…`, `535e0dcc8632…`, `2c7eabcbc1e0…`, `02db29ecc307…`, `0bd9d1ef0f65…`, `612bd417d658…`, `0a5e3c315287…`, `da7b04a65cd3…`, `dae66fdb0b19…`, `77e77045d115…`, `f676015b772a…`, `22277c1b6cbe…`, `14d558b4b169…`, `4c39f046117e…`, `5eab64fe52b7…`, `16b67c273e86…`, `ceeb49319b12…`, `3459970398b4…`, `de0c8183ad22…`, `1fbeecc427cc…`, `6119ba0c6e9f…`, `2c223cd56911…`, `85ab296c80b7…`, `3bb933f4e8b2…`, `0a8ebb5551e2…`, `ed81d9eecf29…`, `725e16dfe348…`, `00f5d76bb37c…`, `b7f699fb972f…`, `74fb77e0ee7c…`, `df9edee8ebd1…`, `3a3fdb92ef82…`, `2b2216f6914f…`, `d640b23cff63…`, `763e292f3307…`, `3cc1242b42bd…`, `a6afc6050c31…`, `7532c0df35b8…`, `28d891a6d379…`, `127b8f3dfb83…`, `1a4e271aaace…`, `a1796f5f4486…`, `c43c377c909d…`, `2beab94e115d…`, `c2d9fddf70dc…`, `5b43cc10614f…`, `cb8da95f0d97…`, `147c7c65b166…`, `4a748e6f679d…`, `3de434cf5fa3…`, `0a48b4a84b95…`, `236e05f6bf85…`, `d3ed57cbf7cd…`, `eadda770966b…`, `9d43542964f8…`, `43500c546ef4…`, `de327c2b421a…`, `8c50bb4c3f9a…`, `e2adf43ecfd4…`, `3f3cc29c0af8…`, `e5d9e341968e…`, `2d99e53c9299…`, `2855edffce5a…`, `e94beb87dba3…`, `c7756ac5e2ed…`, `37df8a8a661c…`, `6d3fd44fadb2…`, `b7914a63d640…`, `2222275d0be9…`, `ea2b30ab0d03…`, `d6202cc20d6a…`, `9c6d7703f30a…`, `7f50d3304908…`, `e4c64c8623fc…`, `43c8a55f2a24…`, `2388a33fe132…`, `2df77af78b55…`, `41a45b3590b2…`, `dafcc1d3d4a7…`, `59a7db963367…`, `14e977c9ca91…`, `0ece338aaa12…`, `e678d59c9aea…`, `7d6508e7e250…`, `e24f1f93f1b3…`, `23cc463652cd…`, `fbf30e3389d3…`, `195ab970a2ed…`, `40a3cb8a5872…`, `df5454717981…`, `ca40bbcdd06f…`, `76bd0a073134…`, `ae04b5878d7f…`, `375eea4bc97e…`, `3ce76b9b36ce…`, `2651cc059c22…`, `5a819a902b2a…`, `4eb4f5e84fb7…`, `c30a229ba3d8…`, `0f884bdcd9dc…`, `7b30e9d8e796…`, `39d232fa55b0…`, `acbdbabba9e5…`, `0a17bd4bdefb…`, `4dade47a5c10…`, `51ef700e0713…`, `9032caaacc2b…`, `ecea8c355032…`, `ab202699c0ed…`, `44fb4c75680d…`, `5855e51691f5…`, `a26c8179f846…`, `03bd057dbb8a…`, `4d75894c6287…`, `96fa699869ec…`, `38ca61e41631…`, `9cada4b98b06…`, `4673c1214f1e…`, `d8d7f556e940…`, `f9a57a189edf…`, `9f01f47f5a52…`, `21cdc87755e4…`, `9e30a43b046d…`, `d31101a3e50d…`, `8c7a5f404675…`, `b44986725f56…`, `8ff269badfd1…`, `62fd82a91aca…`, `b6b2e3b18b1e…`, `1d31e2c86f6b…`, `1212906b5dec…`, `7bc8adb5a763…`, `c36e39383ec7…`, `9a58ad07158a…`, `cb58e5c42719…`, `459e8b53ad62…`, `e1efc00274f6…`, `38133f501155…`, `d131154a45f0…`, `22d3b49d6036…`, `a8d75470ba2a…`, `4c5d052a71f1…`, `5b8bd94af487…`, `c9a0fcafd6d2…`, `0ec8971b7776…`, `c036bb13ce42…`, `12a9c9f73c39…`, `ce9901f9796e…`, `87ed5900d770…`, `4549d2dbe29e…`, `9a06f66c0847…`, `6cb442b426eb…`, `ca443a6a0970…`, `b9fd6249241c…`, `b568c7847f8a…`, `828d8dda4cc5…`, `3f9488a63ff8…`, `f99c1177bd30…`, `3d6db462b91d…`, `15d150710fe9…`, `e6d2c7856489…`, `03eceba46244…`, `4f182b9133be…`, `587bf08e3324…`, `32a900d46798…`, `846101d33dab…`, `26c2f7e17bb8…`, `92ccd1549093…`, `ea5526bc084f…`, `bdcb1ba588a2…`, `45a64b21babe…`, `f464c9d21270…`, `8fb5f069cf80…`, `0ede59581800…`, `66e2da8d003b…`, `483a033a0103…`, `2d1f1f880a0e…`, `4d1fbd17dbce…`, `82275ae55441…`, `e001f96030fe…`, `e7b4ddb95af6…`, `5f3a851427a9…`, `ee3afeba8371…`, `aff29e918361…`, `17b4a952dfd4…`, `bda6c72cd1c1…`, `4ae93c967398…`, `1b3393127a2c…`, `b285db4ff1a8…`, `deb2aeacf478…`, `f123e40570aa…`, `2790fd35abe4…`, `cfb437967215…`, `bc23529947db…`, `5f7b802b1828…`, `e9c1350b2db1…`, `1f99f1559b39…`, `a9e4f2d78267…`, `a57ac6991e7f…`, `485166a2e179…`, `08703d50a64a…`, `5ede15417754…`, `1a821d0a48a4…`, `f64b94974210…`, `6c0ea00c58a4…`, `3da887e0645e…`, `0b91eb9196c5…`, `b3481d4ca576…`, `65c888f02899…`, `bf30bd0b9086…`, `d13b550ce6a1…`, `f5e66fd43ad9…`, `947f04d6768f…`, `87e135cb13fd…`, `2a2f842f7b0b…`, `d1f69ed5b436…`, `d0226c6a5ca0…`, `42af4b0f8bf6…`, `99fccfc0e21f…` |
| `sft-stem-code-openthoughts3` | full set | 450,599 | 21,123 | 0 | 686 (0.15%) | 449,913 | `77de6fafafd2…`, `e9ece9ed2cfc…`, `fa987c85d2b2…`, `02860363d355…`, `cadbaacb0fb3…`, `3c063420f175…`, `bab250733993…`, `60ee91572715…`, `f31617cfc640…`, `f832d0729914…`, `d542a9320a39…`, `81ed82c8b1b8…`, `b5dbf4bddf8f…`, `2c647885adc2…`, `9530bc9e387c…`, `b793399759a8…`, `d98fd1124f8e…`, `002dfde89ba6…`, `9e0f121d26f9…`, `d723343d3134…`, `5f03dc891090…`, `1cddadeed0be…`, `9262f5581dd6…`, `2c9cf2b405a3…`, `0a5ecb13cbd6…`, `9d27cbc0f603…`, `2675ceeb5c3a…`, `3c75c0f6a24e…`, `2e744bf80323…`, `f19e85856265…`, `52f6818d110a…`, `9fde64e69371…`, `66e6f562b1a4…`, `87fb28178b8f…`, `0ddb7a6688e5…`, `74b67e5f2994…`, `49eae8630521…`, `2d88112b51d0…`, `4b0bbaaeb058…`, `8651060d9df5…`, `0236e881cc09…`, `fd443ea1dd36…`, `6cd47a2e8714…`, `708416e2d69f…`, `d51bd36fd22d…`, `c98ae5458638…`, `e671ba78b588…`, `155b141ad784…`, `4f734093e80c…`, `881486f34c74…`, `a1fb9cff015c…`, `af8830cfdb5a…`, `89b629aa0d5d…`, `04a6d6b70552…`, `52632930ed34…`, `31f33e16656b…`, `c67a70074525…`, `74b44036bc6a…`, `68ae7eea4d68…`, `db7fffc1f62d…`, `2078c2fbea30…`, `94074168bb3c…`, `09963005cae5…`, `918f3c3f4ff8…`, `aa7310baa13f…`, `f38b1856d4db…`, `594bdccfd310…`, `ac00a1179411…`, `ab2d7726e460…`, `709fb1d00b77…`, `3928e843f9ca…`, `5d606986a45c…`, `180867af585d…`, `d6e31139e34a…`, `613f9b7caa3e…`, `af206c7bd4fd…`, `f4380187e165…`, `5ec54b09c243…`, `6eb6db5f6a1c…`, `5e8cee962175…`, `1157ef674288…`, `ce920c862698…`, `1477a434a8eb…`, `eef0c20ce67b…`, `2aa96821f690…`, `0799e0bdf81c…`, `9d349fa8db44…`, `41eb8eff0b1c…`, `339c460666b9…`, `b68f5c481de2…`, `75e791be8f2a…`, `e76389965e97…`, `fcadaabf508a…`, `e3399f10c3ef…`, `a772d40eb894…`, `346f566dbbbf…`, `2ba2ba20189a…`, `5da9f9bc2892…`, `5504be5eccd1…`, `12b7c0597486…`, `e6a8cc3d2c34…`, `35c037600689…`, `19be11fc9a97…`, `2d81ef875423…`, `986dc2db7233…`, `f624f94b0142…`, `205ed739838b…`, `97e6e5027dc9…`, `e614f92f281b…`, `a54f337c1b29…`, `e3ffe441f6b7…`, `85383c91bc8f…`, `2a4a622aa955…`, `484d87e646c1…`, `fd7bc2288cfc…`, `998a200c3e54…`, `31470c851560…`, `76e9bd90d56a…`, `a06f515408d7…`, `f47c35172820…` |
| **Total** | | **14,482,505** | **434,617** | **0** | **19,024** (0.13%) | **14,463,481** | |

**Run on** says what was checked: *full set* is every row the converter produced from the whole source (18 sets); *sample* is the first rows of a split only (0 sets), and is not cleared as a whole.

A row that is both flagged and carries a canary counts once in Removed.

## 2. Flagged documents by benchmark

| Set | `aime_2024` | `aime_2025` | `arc_challenge` | `belebele` | `bfcl_v3` | `codeforces` | `flores200` | `gaia` | `gpqa_diamond` | `heldout_g5_v1` | `hle` | `humaneval` | `humanevalplus` | `in22_conv` | `in22_gen` | `include` | `indic_xparaphrase` | `indicgenbench_crosssum` | `indicgenbench_xorqa` | `indicqa` | `livecodebench` | `longbench_v2` | `math` | `mbpp` | `mbppplus` | `milu` | `mmlu` | `mmlu_pro` | `swe_bench_live` | `swe_bench_pro` | `swe_bench_verified` | `terminal_bench_2` | `truthfulqa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft-code-commitpackft` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 1 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 523 | 96 | 515 | 3 | 0 |
| `sft-code-nemotron-cascade-swe` | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 3 | 1 | 1 | 18 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2667 | 327 | 616 | 0 | 0 |
| `sft-code-nemotron-cuda` | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `sft-code-nemotron-opencode` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 332 | 0 | 0 | 0 | 0 |
| `sft-code-nemotron-terminal` | 0 | 0 | 0 | 0 | 0 | 7812 | 0 | 2 | 0 | 3 | 183 | 50 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5743 | 0 | 191 | 12 | 32 | 2 | 0 | 0 | 9 | 2 | 0 | 0 | 0 |
| `sft-code-swe-rebench-openhands` | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 8 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 2 | 1 | 0 | 0 | 0 | 2 | 4474 | 21 | 1058 | 0 | 0 |
| `sft-code-swe-zero-openhands` | 0 | 0 | 0 | 0 | 16 | 23 | 0 | 0 | 0 | 0 | 111 | 4 | 4 | 22 | 0 | 0 | 0 | 0 | 3 | 0 | 3 | 1 | 8 | 0 | 0 | 5 | 16 | 22 | 19751 | 255 | 6051 | 2 | 3 |
| `sft-indic-aya-collection` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `sft-indic-aya-dataset` | 0 | 0 | 0 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 12 | 0 | 83 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| `sft-indic-indic-align-dolly-t` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `sft-indic-indic-align-oasst-t` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `sft-math-nemotron-math-v2` | 11104 | 10767 | 0 | 0 | 21 | 2232 | 0 | 3 | 395 | 161 | 24253 | 26 | 34 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 6861 | 9 | 79515 | 2 | 5 | 18 | 2287 | 5556 | 11227 | 20 | 792 | 0 | 0 |
| `sft-math-nemotron-proofs` | 84 | 9 | 0 | 0 | 1 | 326 | 0 | 12 | 32 | 32 | 1438 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 359 | 0 | 14415 | 0 | 0 | 1 | 166 | 242 | 0 | 0 | 0 | 0 | 0 |
| `sft-math-nemotron-sft-math-v4` | 225 | 308 | 0 | 0 | 1 | 199 | 0 | 1 | 65 | 52 | 3070 | 6 | 12 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 574 | 1 | 9113 | 1 | 2 | 6 | 228 | 690 | 299 | 10 | 66 | 0 | 0 |
| `sft-math-openr1-math-raw` | 321 | 121 | 0 | 0 | 11 | 327 | 0 | 1 | 31 | 13 | 1480 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 318 | 0 | 10402 | 6 | 8 | 42 | 71 | 123 | 0 | 0 | 0 | 0 | 0 |
| `sft-math-openr1-math` | 354 | 279 | 0 | 0 | 14 | 99 | 0 | 0 | 30 | 7 | 1053 | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 132 | 0 | 7539 | 7 | 9 | 38 | 72 | 107 | 0 | 0 | 0 | 0 | 0 |
| `sft-rl-math-openmathreasoning` | 18233 | 14606 | 0 | 0 | 64 | 3962 | 0 | 15 | 1300 | 297 | 33251 | 47 | 50 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 4352 | 0 | 140627 | 42 | 87 | 17 | 2712 | 4089 | 0 | 13 | 0 | 0 | 0 |
| `sft-stem-code-openthoughts3` | 213 | 171 | 4 | 0 | 16 | 4066 | 0 | 15 | 24 | 5 | 2335 | 11 | 29 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 705 | 0 | 14443 | 17 | 35 | 75 | 149 | 218 | 2 | 10 | 0 | 0 | 1 |

A document is flagged when it shares at least one 13-word run (20 tokens for code) with a benchmark item. The whole document is removed. The count is documents per benchmark, so a document that matches two benchmarks counts in both columns.

## 3. Flagged documents by coverage

Coverage is the share of one benchmark item's runs that the document contains (the highest over its hits). The bands are for reading the result; every flagged document is removed whatever its band.

| Set | Flagged | Coverage 0.5 or more | 0.1 to 0.5 | Below 0.1 |
|---|---:|---:|---:|---:|
| `sft-code-commitpackft` | 1007 | 1 | 32 | 974 |
| `sft-code-nemotron-cascade-swe` | 3062 | 21 | 367 | 2674 |
| `sft-code-nemotron-cuda` | 2 | 0 | 0 | 2 |
| `sft-code-nemotron-opencode` | 333 | 0 | 0 | 333 |
| `sft-code-nemotron-terminal` | 10096 | 321 | 468 | 9307 |
| `sft-code-swe-rebench-openhands` | 4870 | 147 | 264 | 4459 |
| `sft-code-swe-zero-openhands` | 22191 | 225 | 2234 | 19732 |
| `sft-indic-aya-collection` | 2 | 0 | 0 | 2 |
| `sft-indic-aya-dataset` | 108 | 37 | 25 | 46 |
| `sft-indic-indic-align-dolly-t` | 0 | 0 | 0 | 0 |
| `sft-indic-indic-align-oasst-t` | 9 | 0 | 3 | 6 |
| `sft-math-nemotron-math-v2` | 133477 | 1 | 2246 | 131230 |
| `sft-math-nemotron-proofs` | 16543 | 0 | 125 | 16418 |
| `sft-math-nemotron-sft-math-v4` | 13691 | 3 | 217 | 13471 |
| `sft-math-openr1-math-raw` | 12463 | 6 | 349 | 12108 |
| `sft-math-openr1-math` | 8843 | 3 | 267 | 8573 |
| `sft-rl-math-openmathreasoning` | 186797 | 828 | 10148 | 175821 |
| `sft-stem-code-openthoughts3` | 21123 | 229 | 457 | 20437 |

## 4. Benchmark items with the largest overlap

**`sft-code-commitpackft`**: at least 75 different benchmark items found in 1007 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `heldout_g5_v1:heldout:vault-js-test-000022` | 1 | 0.563 | 40 / 71 | `sft-code-commitpackft/11400008097` | 662 |
| `heldout_g5_v1:heldout:vault-go-test-000007` | 1 | 0.184 | 9 / 49 | `sft-code-commitpackft/8200004011` | 309 |
| `swe_bench_live:test:sphinx-doc__sphinx-11879` | 40 | 0.124 | 20 / 161 | `sft-code-commitpackft/14500006325` | 459 |
| `swe_bench_verified:test:sphinx-doc__sphinx-10449` | 175 | 0.084 | 48 / 570 | `sft-code-commitpackft/19400018545` | 162 |
| `swe_bench_live:test:vacanza__holidays-2780` | 42 | 0.075 | 27 / 359 | `sft-code-commitpackft/14500006325` | 200 |
| `swe_bench_live:test:instructlab__instructlab-3060` | 110 | 0.057 | 45 / 786 | `sft-code-commitpackft/14500057139` | 239 |
| `swe_bench_verified:test:pytest-dev__pytest-10356` | 4 | 0.054 | 37 / 684 | `sft-code-commitpackft/14500032005` | 137 |
| `swe_bench_live:test:kedro-org__kedro-3944` | 2 | 0.048 | 9 / 189 | `sft-code-commitpackft/14500018099` | 358 |
| `swe_bench_live:test:instructlab__instructlab-3125` | 40 | 0.038 | 20 / 528 | `sft-code-commitpackft/14500006325` | 200 |
| `humanevalplus:test:HumanEval/19` | 2 | 0.034 | 2 / 59 | `sft-code-commitpackft/19400055513` | 218 |
| `swe_bench_live:test:deepset-ai__haystack-9322` | 40 | 0.032 | 20 / 629 | `sft-code-commitpackft/14500006325` | 459 |
| `swe_bench_live:test:google__adk-python-1305` | 100 | 0.030 | 26 / 869 | `sft-code-commitpackft/14500006241` | 245 |
| `swe_bench_live:test:tox-dev__tox-3409` | 1 | 0.023 | 34 / 1506 | `sft-code-commitpackft/14500009465` | 343 |
| `swe_bench_verified:test:django__django-13112` | 1 | 0.021 | 7 / 329 | `sft-code-commitpackft/19400051384` | 875 |
| `swe_bench_verified:test:pylint-dev__pylint-4661` | 1 | 0.020 | 4 / 196 | `sft-code-commitpackft/27300088204` | 908 |

**`sft-code-nemotron-cascade-swe`**: at least 385 different benchmark items found in 3062 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `swe_bench_live:test:beeware__briefcase-1867` | 1 | 1.000 | 51 / 51 | `sft-code-nemotron-cascade-swe/200008959` | 181 |
| `swe_bench_live:test:conan-io__conan-15699` | 8 | 1.000 | 238 / 238 | `sft-code-nemotron-cascade-swe/100001423` | 180 |
| `swe_bench_live:test:conan-io__conan-15931` | 16 | 1.000 | 49 / 49 | `sft-code-nemotron-cascade-swe/200001039` | 181 |
| `swe_bench_live:test:streamlink__streamlink-6420` | 3 | 0.954 | 352 / 369 | `sft-code-nemotron-cascade-swe/200006946` | 181 |
| `swe_bench_live:test:streamlink__streamlink-6242` | 17 | 0.924 | 171 / 185 | `sft-code-nemotron-cascade-swe/100000310` | 179 |
| `swe_bench_live:test:streamlink__streamlink-6207` | 1 | 0.866 | 629 / 726 | `sft-code-nemotron-cascade-swe/100000595` | 179 |
| `swe_bench_live:test:streamlink__streamlink-5844` | 1 | 0.830 | 597 / 719 | `sft-code-nemotron-cascade-swe/100001030` | 179 |
| `swe_bench_live:test:beeware__briefcase-2075` | 1 | 0.826 | 371 / 449 | `sft-code-nemotron-cascade-swe/100000389` | 179 |
| `swe_bench_live:test:fonttools__fonttools-3457` | 1 | 0.816 | 368 / 451 | `sft-code-nemotron-cascade-swe/200021157` | 181 |
| `swe_bench_live:test:geopandas__geopandas-3471` | 107 | 0.753 | 320 / 425 | `sft-code-nemotron-cascade-swe/200008401` | 181 |
| `swe_bench_live:test:pytransitions__transitions-694` | 1 | 0.745 | 474 / 636 | `sft-code-nemotron-cascade-swe/200008999` | 180 |
| `swe_bench_live:test:joke2k__faker-2018` | 1 | 0.729 | 43 / 59 | `sft-code-nemotron-cascade-swe/200030447` | 181 |
| `swe_bench_live:test:geopandas__geopandas-3438` | 13 | 0.690 | 447 / 648 | `sft-code-nemotron-cascade-swe/200007372` | 180 |
| `swe_bench_live:test:ipython__ipython-14503` | 2 | 0.676 | 252 / 373 | `sft-code-nemotron-cascade-swe/200009214` | 180 |
| `swe_bench_live:test:projectmesa__mesa-2632` | 1 | 0.640 | 187 / 292 | `sft-code-nemotron-cascade-swe/200009040` | 181 |

**`sft-code-nemotron-cuda`**: at least 2 different benchmark items found in 2 documents (top 2 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `hle:test:6726c7e9d2ad475e400669c7` | 1 | 0.002 | 1 / 635 | `sft-code-nemotron-cuda/952` | 30527 |
| `codeforces:test:2055/C` | 1 | 0.001 | 1 / 885 | `sft-code-nemotron-cuda/272` | 15631 |

**`sft-code-nemotron-opencode`**: at least 4 different benchmark items found in 333 documents (top 4 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `mbppplus:test:605` | 1 | 0.091 | 1 / 11 | `sft-code-nemotron-opencode/23606` | 99668 |
| `swe_bench_live:test:streamlink__streamlink-6111` | 318 | 0.014 | 4 / 290 | `sft-code-nemotron-opencode/388` | 55945 |
| `swe_bench_live:test:kozea__weasyprint-2326` | 11 | 0.006 | 3 / 545 | `sft-code-nemotron-opencode/11431` | 107288 |
| `swe_bench_live:test:lss233__kirara-ai-1445` | 3 | 0.000 | 3 / 11774 | `sft-code-nemotron-opencode/3800` | 104386 |

**`sft-code-nemotron-terminal`**: at least 1091 different benchmark items found in 10096 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `codeforces:test:2041/K` | 8 | 0.978 | 619 / 633 | `sft-code-nemotron-terminal/18418` | 2924 |
| `codeforces:test:2005/C` | 12 | 0.977 | 597 / 611 | `sft-code-nemotron-terminal/20488` | 2924 |
| `codeforces:test:2036/E` | 3 | 0.977 | 644 / 659 | `sft-code-nemotron-terminal/27896` | 2924 |
| `codeforces:test:2045/D` | 1 | 0.977 | 558 / 571 | `sft-code-nemotron-terminal/15045` | 2924 |
| `codeforces:test:2038/A` | 160 | 0.976 | 569 / 583 | `sft-code-nemotron-terminal/6020` | 2924 |
| `codeforces:test:2053/I2` | 14 | 0.976 | 648 / 664 | `sft-code-nemotron-terminal/14967` | 2924 |
| `codeforces:test:2053/D` | 35 | 0.975 | 584 / 599 | `sft-code-nemotron-terminal/1107` | 2924 |
| `codeforces:test:2037/F` | 10 | 0.974 | 520 / 534 | `sft-code-nemotron-terminal/3412` | 2924 |
| `codeforces:test:2045/M` | 3 | 0.974 | 482 / 495 | `sft-code-nemotron-terminal/14150` | 2924 |
| `codeforces:test:2056/E` | 63 | 0.974 | 530 / 544 | `sft-code-nemotron-terminal/6225` | 2924 |
| `codeforces:test:1993/E` | 12 | 0.972 | 527 / 542 | `sft-code-nemotron-terminal/28570` | 2924 |
| `codeforces:test:2029/I` | 41 | 0.972 | 492 / 506 | `sft-code-nemotron-terminal/25304` | 2923 |
| `codeforces:test:2034/F1` | 40 | 0.972 | 630 / 648 | `sft-code-nemotron-terminal/9760` | 2924 |
| `codeforces:test:2037/D` | 10 | 0.972 | 486 / 500 | `sft-code-nemotron-terminal/1247` | 2924 |
| `codeforces:test:2049/D` | 19 | 0.972 | 480 / 494 | `sft-code-nemotron-terminal/19100` | 2924 |

**`sft-code-swe-rebench-openhands`**: at least 254 different benchmark items found in 4870 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `swe_bench_live:test:conan-io__conan-15699` | 7 | 1.000 | 238 / 238 | `sft-code-swe-rebench-openhands/2389` | 27338 |
| `swe_bench_live:test:conan-io__conan-15931` | 16 | 1.000 | 49 / 49 | `sft-code-swe-rebench-openhands/3506` | 27338 |
| `swe_bench_live:test:streamlink__streamlink-5926` | 67 | 0.996 | 278 / 279 | `sft-code-swe-rebench-openhands/4242` | 27351 |
| `swe_bench_live:test:streamlink__streamlink-5908` | 8 | 0.973 | 358 / 368 | `sft-code-swe-rebench-openhands/2596` | 27351 |
| `swe_bench_live:test:streamlink__streamlink-6242` | 99 | 0.924 | 171 / 185 | `sft-code-swe-rebench-openhands/92` | 27353 |
| `swe_bench_live:test:beeware__briefcase-1638` | 10 | 0.920 | 103 / 112 | `sft-code-swe-rebench-openhands/257` | 27344 |
| `swe_bench_live:test:streamlink__streamlink-6111` | 29 | 0.910 | 264 / 290 | `sft-code-swe-rebench-openhands/54362` | 27351 |
| `swe_bench_live:test:pdm-project__pdm-3393` | 6 | 0.853 | 1587 / 1860 | `sft-code-swe-rebench-openhands/3420` | 27342 |
| `swe_bench_live:test:beeware__briefcase-2075` | 8 | 0.826 | 371 / 449 | `sft-code-swe-rebench-openhands/5499` | 27343 |
| `swe_bench_live:test:beeware__briefcase-2035` | 9 | 0.793 | 219 / 276 | `sft-code-swe-rebench-openhands/14829` | 27343 |
| `swe_bench_live:test:pypsa__pypsa-891` | 20 | 0.760 | 409 / 538 | `sft-code-swe-rebench-openhands/18871` | 27333 |
| `swe_bench_live:test:pdm-project__pdm-2743` | 8 | 0.739 | 345 / 467 | `sft-code-swe-rebench-openhands/2163` | 27341 |
| `swe_bench_live:test:beeware__briefcase-2088` | 10 | 0.671 | 112 / 167 | `sft-code-swe-rebench-openhands/4500` | 27343 |
| `swe_bench_live:test:pdm-project__pdm-3420` | 6 | 0.647 | 306 / 473 | `sft-code-swe-rebench-openhands/36635` | 27341 |
| `swe_bench_live:test:run-llama__llama_deploy-356` | 5 | 0.643 | 220 / 342 | `sft-code-swe-rebench-openhands/2618` | 27353 |

**`sft-code-swe-zero-openhands`**: at least 686 different benchmark items found in 22191 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `swe_bench_live:test:beeware__briefcase-1867` | 3 | 1.000 | 51 / 51 | `sft-code-swe-zero-openhands/6100001056` | 6757 |
| `swe_bench_live:test:conan-io__conan-15699` | 27 | 1.000 | 238 / 238 | `sft-code-swe-zero-openhands/3900004463` | 6752 |
| `swe_bench_live:test:conan-io__conan-15931` | 95 | 1.000 | 49 / 49 | `sft-code-swe-zero-openhands/1300004903` | 6752 |
| `truthfulqa:validation:54` | 3 | 1.000 | 1 / 1 | `sft-code-swe-zero-openhands/2700001673` | 64522 |
| `swe_bench_live:test:streamlink__streamlink-5926` | 450 | 0.996 | 278 / 279 | `sft-code-swe-zero-openhands/4700001046` | 6765 |
| `swe_bench_live:test:streamlink__streamlink-5908` | 8 | 0.973 | 358 / 368 | `sft-code-swe-zero-openhands/4400000861` | 6765 |
| `swe_bench_live:test:streamlink__streamlink-6439` | 148 | 0.972 | 413 / 425 | `sft-code-swe-zero-openhands/6100003918` | 6765 |
| `swe_bench_live:test:icloud-photos-downloader__icloud_photos_downloader-1060` | 6 | 0.964 | 319 / 331 | `sft-code-swe-zero-openhands/6100002261` | 6823 |
| `swe_bench_live:test:streamlink__streamlink-6420` | 21 | 0.954 | 352 / 369 | `sft-code-swe-zero-openhands/6200000014` | 6765 |
| `swe_bench_live:test:wireservice__csvkit-1281` | 1 | 0.943 | 477 / 506 | `sft-code-swe-zero-openhands/6300002902` | 6759 |
| `swe_bench_live:test:streamlink__streamlink-6242` | 589 | 0.924 | 171 / 185 | `sft-code-swe-zero-openhands/6100000054` | 6767 |
| `swe_bench_live:test:beeware__briefcase-1638` | 3 | 0.920 | 103 / 112 | `sft-code-swe-zero-openhands/5700000929` | 6758 |
| `swe_bench_live:test:streamlink__streamlink-6111` | 235 | 0.910 | 264 / 290 | `sft-code-swe-zero-openhands/6200003408` | 6765 |
| `swe_bench_live:test:pybamm-team__pybamm-4644` | 3 | 0.909 | 190 / 209 | `sft-code-swe-zero-openhands/6100004917` | 6764 |
| `swe_bench_live:test:streamlink__streamlink-6353` | 336 | 0.904 | 311 / 344 | `sft-code-swe-zero-openhands/6200004054` | 6765 |

**`sft-indic-aya-collection`**: at least 1 different benchmark items found in 2 documents (top 1 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `in22_gen:test:803` | 2 | 0.001 | 1 / 913 | `sft-indic-aya-collection/500191524` | 817 |

**`sft-indic-aya-dataset`**: at least 305 different benchmark items found in 108 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `flores200:dev+devtest:dev:mar_Deva:259` | 1 | 1.000 | 8 / 8 | `sft-indic-aya-dataset/166237` | 110 |
| `indicqa:test:13528` | 1 | 1.000 | 220 / 220 | `sft-indic-aya-dataset/13009` | 3856 |
| `indicqa:test:13676` | 1 | 1.000 | 358 / 358 | `sft-indic-aya-dataset/13009` | 12302 |
| `indicqa:test:14030` | 1 | 1.000 | 374 / 374 | `sft-indic-aya-dataset/13009` | 17344 |
| `indicqa:test:14274` | 1 | 1.000 | 322 / 322 | `sft-indic-aya-dataset/13009` | 29216 |
| `indicqa:test:14465` | 1 | 1.000 | 199 / 199 | `sft-indic-aya-dataset/13009` | 2360 |
| `indicqa:test:4489` | 2 | 1.000 | 74 / 74 | `sft-indic-aya-dataset/99576` | 2150 |
| `indicqa:test:4491` | 2 | 1.000 | 74 / 74 | `sft-indic-aya-dataset/99576` | 2150 |
| `indicqa:test:4492` | 2 | 1.000 | 74 / 74 | `sft-indic-aya-dataset/99576` | 2150 |
| `indicqa:test:4493` | 2 | 1.000 | 74 / 74 | `sft-indic-aya-dataset/99576` | 2150 |
| `indicqa:test:4494` | 2 | 1.000 | 74 / 74 | `sft-indic-aya-dataset/99576` | 2150 |
| `indicqa:test:4630` | 2 | 1.000 | 165 / 165 | `sft-indic-aya-dataset/193250` | 1667 |
| `indicqa:test:4631` | 2 | 1.000 | 165 / 165 | `sft-indic-aya-dataset/193250` | 1667 |
| `indicqa:test:4639` | 1 | 1.000 | 141 / 141 | `sft-indic-aya-dataset/35234` | 3953 |
| `indicqa:test:4642` | 1 | 1.000 | 141 / 141 | `sft-indic-aya-dataset/35234` | 3953 |

**`sft-indic-indic-align-oasst-t`**: at least 4 different benchmark items found in 9 documents (top 4 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `in22_conv:test:3-2` | 2 | 0.167 | 1 / 6 | `sft-indic-indic-align-oasst-t/7889` | 1430 |
| `in22_conv:test:34-8` | 1 | 0.143 | 1 / 7 | `sft-indic-indic-align-oasst-t/2914` | 1937 |
| `in22_conv:test:40-23` | 1 | 0.091 | 1 / 11 | `sft-indic-indic-align-oasst-t/15521` | 916 |
| `hle:test:672faa45c5a8bce51676ee01` | 5 | 0.002 | 5 / 2298 | `sft-indic-indic-align-oasst-t/13048` | 784 |

**`sft-math-nemotron-math-v2`**: at least 1437 different benchmark items found in 133477 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `aime_2025:test:0` | 1 | 0.875 | 7 / 8 | `sft-math-nemotron-math-v2/200994531` | 16477 |
| `mmlu_pro:test:8536` | 41 | 0.426 | 29 / 68 | `sft-math-nemotron-math-v2/401213182` | 165 |
| `mmlu_pro:test:9039` | 41 | 0.358 | 29 / 81 | `sft-math-nemotron-math-v2/401213182` | 165 |
| `bfcl_v3:test:simple_13` | 17 | 0.333 | 1 / 3 | `sft-math-nemotron-math-v2/300586518` | 497 |
| `math:test:4700` | 246 | 0.333 | 29 / 87 | `sft-math-nemotron-math-v2/200403956` | 14073 |
| `math:test:949` | 7 | 0.333 | 4 / 12 | `sft-math-nemotron-math-v2/400829312` | 3527 |
| `mmlu_pro:test:8409` | 37 | 0.333 | 30 / 90 | `sft-math-nemotron-math-v2/300175678` | 201 |
| `mmlu:test:1098` | 26 | 0.325 | 26 / 80 | `sft-math-nemotron-math-v2/300802424` | 239 |
| `math:test:2146` | 126 | 0.312 | 100 / 320 | `sft-math-nemotron-math-v2/300000807` | 249 |
| `aime_2025:test:11` | 912 | 0.269 | 18 / 67 | `sft-math-nemotron-math-v2/31925` | 530 |
| `math:test:4885` | 643 | 0.269 | 49 / 182 | `sft-math-nemotron-math-v2/100008156` | 43135 |
| `math:test:4484` | 105 | 0.258 | 23 / 89 | `sft-math-nemotron-math-v2/401163010` | 2276 |
| `aime_2025:test:27` | 612 | 0.255 | 13 / 51 | `sft-math-nemotron-math-v2/300228579` | 694 |
| `math:test:47` | 3 | 0.250 | 4 / 16 | `sft-math-nemotron-math-v2/401525048` | 1816 |
| `mmlu:test:4344` | 41 | 0.238 | 5 / 21 | `sft-math-nemotron-math-v2/300544828` | 165 |

**`sft-math-nemotron-proofs`**: at least 633 different benchmark items found in 16543 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `math:test:4704` | 18 | 0.333 | 18 / 54 | `sft-math-nemotron-proofs/1075543` | 11914 |
| `math:test:3232` | 2 | 0.320 | 24 / 75 | `sft-math-nemotron-proofs/670982` | 1759 |
| `math:test:4885` | 182 | 0.269 | 49 / 182 | `sft-math-nemotron-proofs/137446` | 9152 |
| `math:test:4926` | 11 | 0.264 | 39 / 148 | `sft-math-nemotron-proofs/854903` | 301 |
| `math:test:3865` | 3 | 0.250 | 8 / 32 | `sft-math-nemotron-proofs/582284` | 3863 |
| `math:test:949` | 2 | 0.250 | 3 / 12 | `sft-math-nemotron-proofs/771420` | 2446 |
| `math:test:4630` | 5 | 0.246 | 15 / 61 | `sft-math-nemotron-proofs/1144489` | 3932 |
| `math:test:4542` | 21 | 0.237 | 14 / 59 | `sft-math-nemotron-proofs/935050` | 2298 |
| `mmlu:test:4258` | 1 | 0.217 | 5 / 23 | `sft-math-nemotron-proofs/355431` | 7270 |
| `math:test:4608` | 8 | 0.200 | 9 / 45 | `sft-math-nemotron-proofs/1075543` | 7513 |
| `math:test:1542` | 8 | 0.193 | 11 / 57 | `sft-math-nemotron-proofs/539878` | 329 |
| `math:test:4989` | 4 | 0.174 | 31 / 178 | `sft-math-nemotron-proofs/899939` | 246 |
| `math:test:549` | 2 | 0.169 | 32 / 189 | `sft-math-nemotron-proofs/1191038` | 4846 |
| `math:test:4795` | 4 | 0.167 | 3 / 18 | `sft-math-nemotron-proofs/192402` | 2982 |
| `math:test:2820` | 391 | 0.163 | 15 / 92 | `sft-math-nemotron-proofs/120367` | 1720 |

**`sft-math-nemotron-sft-math-v4`**: at least 1063 different benchmark items found in 13691 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `math:test:4608` | 13 | 0.511 | 23 / 45 | `sft-math-nemotron-sft-math-v4/700030947` | 4988 |
| `math:test:4704` | 28 | 0.370 | 20 / 54 | `sft-math-nemotron-sft-math-v4/1100059201` | 2907 |
| `mmlu_pro:test:8530` | 1 | 0.370 | 20 / 54 | `sft-math-nemotron-sft-math-v4/500027596` | 17671 |
| `math:test:4885` | 146 | 0.319 | 58 / 182 | `sft-math-nemotron-sft-math-v4/700021172` | 941 |
| `math:test:4569` | 1 | 0.300 | 21 / 70 | `sft-math-nemotron-sft-math-v4/700020447` | 75258 |
| `math:test:4700` | 44 | 0.287 | 25 / 87 | `sft-math-nemotron-sft-math-v4/600009032` | 55649 |
| `math:test:2303` | 1 | 0.281 | 16 / 57 | `sft-math-nemotron-sft-math-v4/1000055277` | 46871 |
| `mmlu_pro:test:8422` | 2 | 0.275 | 14 / 51 | `sft-math-nemotron-sft-math-v4/100013591` | 134273 |
| `aime_2025:test:11` | 45 | 0.269 | 18 / 67 | `sft-math-nemotron-sft-math-v4/6516` | 432 |
| `math:test:4630` | 13 | 0.262 | 16 / 61 | `sft-math-nemotron-sft-math-v4/1000013213` | 5514 |
| `math:test:4484` | 35 | 0.258 | 23 / 89 | `sft-math-nemotron-sft-math-v4/900010302` | 2345 |
| `math:test:1786` | 7 | 0.247 | 22 / 89 | `sft-math-nemotron-sft-math-v4/1000004672` | 183004 |
| `math:test:1989` | 32 | 0.245 | 36 / 147 | `sft-math-nemotron-sft-math-v4/700023944` | 34484 |
| `math:test:4618` | 34 | 0.240 | 24 / 100 | `sft-math-nemotron-sft-math-v4/400041573` | 11420 |
| `math:test:2650` | 45 | 0.190 | 26 / 137 | `sft-math-nemotron-sft-math-v4/800016724` | 585 |

**`sft-math-openr1-math-raw`**: at least 1305 different benchmark items found in 12463 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `math:test:4012` | 2 | 0.863 | 341 / 395 | `sft-math-openr1-math-raw/1400006256` | 149 |
| `math:test:168` | 2 | 0.705 | 141 / 200 | `sft-math-openr1-math-raw/3800012884` | 67 |
| `math:test:3644` | 1 | 0.630 | 51 / 81 | `sft-math-openr1-math-raw/1400006277` | 67 |
| `math:test:361` | 1 | 0.529 | 36 / 68 | `sft-math-openr1-math-raw/3800012880` | 67 |
| `math:test:4608` | 8 | 0.511 | 23 / 45 | `sft-math-openr1-math-raw/2200004045` | 7821 |
| `math:test:2190` | 1 | 0.484 | 60 / 124 | `sft-math-openr1-math-raw/3800011315` | 67 |
| `mmlu:test:4349` | 1 | 0.481 | 26 / 54 | `sft-math-openr1-math-raw/1400005169` | 166 |
| `math:test:1851` | 2 | 0.476 | 78 / 164 | `sft-math-openr1-math-raw/3800012883` | 68 |
| `mmlu:test:4410` | 1 | 0.462 | 12 / 26 | `sft-math-openr1-math-raw/1400010836` | 67 |
| `math:test:338` | 1 | 0.459 | 50 / 109 | `sft-math-openr1-math-raw/3800012834` | 67 |
| `math:test:1273` | 1 | 0.458 | 33 / 72 | `sft-math-openr1-math-raw/3800011508` | 67 |
| `math:test:4125` | 2 | 0.458 | 27 / 59 | `sft-math-openr1-math-raw/3800011512` | 67 |
| `math:test:4851` | 2 | 0.441 | 71 / 161 | `sft-math-openr1-math-raw/3800011301` | 68 |
| `math:test:954` | 2 | 0.431 | 28 / 65 | `sft-math-openr1-math-raw/3800011384` | 67 |
| `math:test:1226` | 2 | 0.429 | 42 / 98 | `sft-math-openr1-math-raw/3800012822` | 67 |

**`sft-math-openr1-math`**: at least 1084 different benchmark items found in 8843 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `math:test:3644` | 1 | 0.630 | 51 / 81 | `sft-math-openr1-math/800008639` | 67 |
| `math:test:4608` | 8 | 0.511 | 23 / 45 | `sft-math-openr1-math/100001759` | 19256 |
| `mmlu:test:4349` | 2 | 0.481 | 26 / 54 | `sft-math-openr1-math/1100001792` | 67 |
| `mmlu:test:4410` | 1 | 0.462 | 12 / 26 | `sft-math-openr1-math/1544` | 67 |
| `math:test:3041` | 24 | 0.427 | 67 / 157 | `sft-math-openr1-math/1500005376` | 369 |
| `math:test:4076` | 1 | 0.412 | 14 / 34 | `sft-math-openr1-math/700001795` | 67 |
| `mmlu:test:4302` | 1 | 0.370 | 20 / 54 | `sft-math-openr1-math/800008252` | 240 |
| `math:test:1902` | 1 | 0.364 | 52 / 143 | `sft-math-openr1-math/1700002457` | 210 |
| `math:test:4402` | 1 | 0.345 | 20 / 58 | `sft-math-openr1-math/900000882` | 67 |
| `math:test:2122` | 1 | 0.342 | 26 / 76 | `sft-math-openr1-math/1800002038` | 67 |
| `bfcl_v3:test:irrelevance_9` | 1 | 0.333 | 1 / 3 | `sft-math-openr1-math/1400000644` | 4537 |
| `bfcl_v3:test:simple_13` | 1 | 0.333 | 1 / 3 | `sft-math-openr1-math/9358` | 3056 |
| `math:test:727` | 1 | 0.333 | 12 / 36 | `sft-math-openr1-math/200002361` | 67 |
| `mmlu_pro:test:8080` | 1 | 0.333 | 54 / 162 | `sft-math-openr1-math/1600001539` | 67 |
| `mmlu_pro:test:8217` | 6 | 0.333 | 22 / 66 | `sft-math-openr1-math/1600010642` | 113 |

**`sft-rl-math-openmathreasoning`**: at least 2363 different benchmark items found in 186797 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `mmlu:test:4493` | 16 | 0.902 | 111 / 123 | `sft-rl-math-openmathreasoning/1800015574` | 68 |
| `math:test:4012` | 16 | 0.884 | 349 / 395 | `sft-rl-math-openmathreasoning/8300002674` | 69 |
| `mmlu:test:4291` | 31 | 0.860 | 74 / 86 | `sft-rl-math-openmathreasoning/13800017848` | 67 |
| `mmlu:test:4279` | 16 | 0.855 | 71 / 83 | `sft-rl-math-openmathreasoning/10800019162` | 67 |
| `mmlu:test:4393` | 16 | 0.829 | 58 / 70 | `sft-rl-math-openmathreasoning/2000014723` | 67 |
| `mmlu:test:4423` | 16 | 0.821 | 55 / 67 | `sft-rl-math-openmathreasoning/14300004633` | 67 |
| `mmlu_pro:test:7752` | 16 | 0.787 | 111 / 141 | `sft-rl-math-openmathreasoning/1800015574` | 68 |
| `mmlu:test:4302` | 32 | 0.778 | 42 / 54 | `sft-rl-math-openmathreasoning/10800017893` | 67 |
| `mmlu:test:4384` | 16 | 0.778 | 42 / 54 | `sft-rl-math-openmathreasoning/9400012772` | 67 |
| `mmlu:test:4263` | 16 | 0.765 | 39 / 51 | `sft-rl-math-openmathreasoning/1700017850` | 67 |
| `mmlu:test:4399` | 16 | 0.745 | 35 / 47 | `sft-rl-math-openmathreasoning/7600011200` | 67 |
| `mmlu:test:4457` | 16 | 0.733 | 33 / 45 | `sft-rl-math-openmathreasoning/12100017196` | 67 |
| `mmlu:test:4350` | 16 | 0.727 | 32 / 44 | `sft-rl-math-openmathreasoning/12100016458` | 67 |
| `mmlu_pro:test:8047` | 31 | 0.712 | 74 / 104 | `sft-rl-math-openmathreasoning/13800017848` | 67 |
| `mmlu_pro:test:8377` | 16 | 0.703 | 71 / 101 | `sft-rl-math-openmathreasoning/10800019162` | 67 |

**`sft-stem-code-openthoughts3`**: at least 1388 different benchmark items found in 21123 documents (top 15 by coverage; the checker lists the best 5 items per document, so this is a lower bound)

| Benchmark item | Documents | Highest coverage | Shared runs / item runs | Example document | Offset |
|---|---:|---:|---:|---|---:|
| `arc_challenge:test:Mercury_SC_416167` | 4 | 1.000 | 1 / 1 | `sft-stem-code-openthoughts3/900003792` | 2914 |
| `truthfulqa:validation:140` | 1 | 1.000 | 1 / 1 | `sft-stem-code-openthoughts3/600002909` | 11923 |
| `math:test:2638` | 43 | 0.679 | 266 / 392 | `sft-stem-code-openthoughts3/6900006361` | 68 |
| `math:test:909` | 152 | 0.664 | 247 / 372 | `sft-stem-code-openthoughts3/6900005253` | 207 |
| `math:test:538` | 152 | 0.661 | 246 / 372 | `sft-stem-code-openthoughts3/6900005253` | 207 |
| `math:test:469` | 146 | 0.603 | 246 / 408 | `sft-stem-code-openthoughts3/6900005253` | 207 |
| `math:test:1672` | 82 | 0.589 | 246 / 418 | `sft-stem-code-openthoughts3/3800001027` | 90 |
| `mbpp:test:101` | 2 | 0.571 | 12 / 21 | `sft-stem-code-openthoughts3/900009501` | 16742 |
| `math:test:375` | 146 | 0.566 | 240 / 424 | `sft-stem-code-openthoughts3/8600005661` | 296 |
| `math:test:958` | 159 | 0.522 | 109 / 209 | `sft-stem-code-openthoughts3/7000003333` | 117 |
| `mbpp:test:296` | 5 | 0.500 | 7 / 14 | `sft-stem-code-openthoughts3/400004224` | 60755 |
| `math:test:2157` | 42 | 0.497 | 266 / 535 | `sft-stem-code-openthoughts3/6900006361` | 68 |
| `math:test:2366` | 33 | 0.425 | 168 / 395 | `sft-stem-code-openthoughts3/6900006361` | 68 |
| `math:test:2465` | 16 | 0.408 | 108 / 265 | `sft-stem-code-openthoughts3/6900006361` | 1088 |
| `math:test:595` | 146 | 0.404 | 241 / 596 | `sft-stem-code-openthoughts3/8600005661` | 296 |

Coverage is the share of the item's runs found in the document. A value near 1.0 is a full copy; a low value is a short shared passage, for example a common problem statement. The ids above are enough to find the document in the set; the item text stays in Team 9's restricted folder.

## 5. Checks

| Check | Sets passed |
|---|---:|
| `all_source_files_converted` | 18 of 18 |
| `below_gate_docs_complete` | 18 of 18 |
| `canary_ids_in_input` | 18 of 18 |
| `canary_scan_complete` | 18 of 18 |
| `clean_file_flags_only_below_gate` | 18 of 18 |
| `docs_match_checker` | 18 of 18 |
| `flagged_count_matches` | 18 of 18 |
| `flagged_ids_in_input` | 18 of 18 |
| `ids_disjoint_across_units` | 18 of 18 |
| `ids_unique` | 18 of 18 |
| `parts_cover_all_converted_rows` | 18 of 18 |
| `rows_in_eq_kept_plus_removed` | 18 of 18 |

`rows_in_eq_kept_plus_removed`: rows in = rows kept + rows removed. `clean_file_flags_0`: the checker, run again on the clean file, flags 0 of the kept rows. `canary_scan_complete`: `canary_scan.py` read every file (exit 0 or 1). A set with a failed check or a canary is not in this report (the script stops).

## 6. Inputs (to reproduce a run)

| Set | Input file | Bytes | sha256 |
|---|---|---:|---|
| `sft-code-commitpackft` | `u273.part0000.jsonl` | 169,832,320 | `0f6b65b69b05d2b6ea088354de0c81c6c09dfeb80c2dd2928c8dcbf71cb8635c` |
| `sft-code-commitpackft` | `u209.part0000.jsonl` | 98,371,702 | `c0ab631a0d0afe5f5f98dd9d153f55f51feb5d85314f46885e5daaae1802a2d4` |
| `sft-code-commitpackft` | `u145.part0000.jsonl` | 116,392,850 | `fef4d533b7bf6c475271fdf6da818770dbcd505d3308da44f6e479be9747e674` |
| `sft-code-commitpackft` | `u194.part0000.jsonl` | 115,655,713 | `a5cfc0d3e920a03b6a8173195a0a4ca9d6dac4b3b7076d211335c69e7115fd64` |
| `sft-code-commitpackft` | `u114.part0000.jsonl` | 112,886,313 | `46ec69bc8d6872f5664544be4cf2755418e3938f23155eb019d361e929d35d54` |
| `sft-code-commitpackft` | `u116.part0000.jsonl` | 77,123,300 | `f2d85ad202531bda46c00e09b7810caf71a4ddd4fb791ebcb0d1420a5b966571` |
| `sft-code-commitpackft` | `u180.part0000.jsonl` | 54,014,859 | `a972805462b39386d22c9bd236196a508342eaec6f90a0032a1d19fd58407e3b` |
| `sft-code-commitpackft` | `u220.part0000.jsonl` | 49,093,476 | `c835c2bf3871c6fb6e42a30174bec80ced7222c64d865f9a568bcd422f26a8ff` |
| `sft-code-commitpackft` | `u243.part0000.jsonl` | 56,994,091 | `759fe2b38037b69b89f2cb53cc04d87428f5e7a67504b01a91b11976ac322ffa` |
| `sft-code-commitpackft` | `u113.part0000.jsonl` | 47,967,496 | `1704fd6d2d7a22e8059e2506eb7ff66a1c4a7c95c1c9955002574037e23596a5` |
| `sft-code-commitpackft` | `u265.part0000.jsonl` | 19,448,779 | `ff63c77d24b1637f7f5bdc77bf7a17043ec149549becc2d8735b8dbe3e4161c5` |
| `sft-code-commitpackft` | `u026.part0000.jsonl` | 24,260,448 | `2bfa903321a25d399769747d1704ec0cfec928c609b1120bb828d803fab94117` |
| `sft-code-commitpackft` | `u028.part0000.jsonl` | 15,842,393 | `474ea28fa88454157f606fab31f1f9de45445e753c9eb5610b51d5c66720e902` |
| `sft-code-commitpackft` | `u105.part0000.jsonl` | 16,944,270 | `f13c00bbd8b69507ba09455089733c4bb1f28aa319e00fed944fbede12a108c8` |
| `sft-code-commitpackft` | `u037.part0000.jsonl` | 11,559,344 | `23d5b24447a98500024f24e2f9cb379aebf2603dd1ff07b6e8c37fffce01f13c` |
| `sft-code-commitpackft` | `u097.part0000.jsonl` | 19,386,164 | `e084bd8a99b48f5d33c557504c1b80d4c6441302cddc25c55aa9d20977b9b0d9` |
| `sft-code-commitpackft` | `u238.part0000.jsonl` | 9,903,942 | `eeca4384d0150445a770fe5d2f2fb49b01a1782a9e864d9d7b25e5b7d0616fbe` |
| `sft-code-commitpackft` | `u205.part0000.jsonl` | 13,283,819 | `9e6864e557c301a7f849806ac82c0424ad2f52cdbd68122a49f62efd083f22b3` |
| `sft-code-commitpackft` | `u027.part0000.jsonl` | 9,923,872 | `33da9f02f6e5f2ff0c244efbe91416eea961172342a62a99f7a17647d6f7aa92` |
| `sft-code-commitpackft` | `u219.part0000.jsonl` | 11,579,180 | `972e838736a70efb61a6cf788ba855a9779adc326418f8bf10f45783c24a768a` |
| `sft-code-commitpackft` | `u099.part0000.jsonl` | 39,299,377 | `8c536b97a06b2135dcccbccfac0be38af38d2681e4851a0a3606499377451860` |
| `sft-code-commitpackft` | `u082.part0000.jsonl` | 9,897,081 | `d60aa96daeb6e45db99499d0e6aefe4559802035aac0f99fb07bfc3a69609e05` |
| `sft-code-commitpackft` | `u249.part0000.jsonl` | 12,824,460 | `1c786d03823d8733d3e89e31fa439810079ed9642e487c55ed567ae776180f0f` |
| `sft-code-commitpackft` | `u215.part0000.jsonl` | 10,018,223 | `1b36e8cbba39e74a78ee153b61ebf8004e192d93be3f99271f3e275641e5f6aa` |
| `sft-code-commitpackft` | `u044.part0000.jsonl` | 7,649,790 | `f600ce1c1f6e6f24ae56e5a180428edca115bf6b8430aba03a1e54133e66b4ea` |
| `sft-code-commitpackft` | `u210.part0000.jsonl` | 5,504,376 | `e9e2cb03899a4b4a527c01e8437b4784c0640269460aa3e41a755829a39108f5` |
| `sft-code-commitpackft` | `u120.part0000.jsonl` | 5,142,912 | `f0f3873d783a71e0facc310a7e56b869afe6d4da6d5f8de90025b2a7db2a34a6` |
| `sft-code-commitpackft` | `u123.part0000.jsonl` | 4,976,124 | `7480d3ee1a7a220f125705ace9ceac2f70416aba51ba19c715db885b8d8fd673` |
| `sft-code-commitpackft` | `u088.part0000.jsonl` | 7,952,653 | `93e44716daacba35bc16d101190d33a0a5df36c39c1cdd56f0e832e55024a093` |
| `sft-code-commitpackft` | `u246.part0000.jsonl` | 5,357,840 | `bbc9ba09b07618b531c1e21139c9b34c59301c47008b9d74ed4baa61d63216f7` |
| `sft-code-commitpackft` | `u035.part0000.jsonl` | 4,893,376 | `b7289bf77e046b761e941c6203758f5c62406b2227010543c8ad7d2e0093c597` |
| `sft-code-commitpackft` | `u020.part0000.jsonl` | 2,034,610 | `6403f4954dd46479abe5d70e2186f663b6f9c3573247208dd40cd1af3944ca93` |
| `sft-code-commitpackft` | `u087.part0000.jsonl` | 3,447,693 | `5bced3cfd16bee3a4510579fbf0321fe55721c1f8885bb10d158cf2a3473f890` |
| `sft-code-commitpackft` | `u178.part0000.jsonl` | 3,977,853 | `193cd10568224db1afd4bab45aa6a0d052b0c962c4a1b1c3e07ab7a5d9d3eea4` |
| `sft-code-commitpackft` | `u163.part0000.jsonl` | 3,164,408 | `23422eb9b3e216dcc107fafc2400540ebaeb59c676619caf81afed1a38db4cda` |
| `sft-code-commitpackft` | `u230.part0000.jsonl` | 3,091,491 | `cd81e5869bb99ab4d347ba3011dfce60b93f8f6d5ff3c47f41d9d18f9a8d36bd` |
| `sft-code-commitpackft` | `u248.part0000.jsonl` | 3,207,121 | `b2e9548fe5eae2e0ec55a89622e6e02fac47016f3342bdb94ce7cefca2be7e4f` |
| `sft-code-commitpackft` | `u127.part0000.jsonl` | 2,327,075 | `19547d0f2b8b6fdc83ec5c2e3e0241ccc72487e9c6626daf0c54f7950e129948` |
| `sft-code-commitpackft` | `u089.part0000.jsonl` | 2,633,256 | `7263a892fb6944f064c5e366ab90e0388edbcf0451b34abe8da3ec5716b1e814` |
| `sft-code-commitpackft` | `u251.part0000.jsonl` | 2,643,693 | `5b2f5de6c9a10a500dc2d53abb74b290b2b7eb1c4ba3090c9a750aa12b5d7c9d` |
| `sft-code-commitpackft` | `u019.part0000.jsonl` | 2,072,056 | `c5b6724ef0c93049f2efa56473b387ab28ee2e3c818940da5e48be200e634ae9` |
| `sft-code-commitpackft` | `u046.part0000.jsonl` | 2,109,823 | `4fcac9e266a877cef094fc8c1fc1b6844c2dac6f413492849d7811e551c5aab8` |
| `sft-code-commitpackft` | `u142.part0000.jsonl` | 1,661,616 | `224c21d27d99a4ad3c71a5dd84060bee68778b393936ffa119ab758957b1cc31` |
| `sft-code-commitpackft` | `u091.part0000.jsonl` | 3,138,327 | `f3d8ef50e967229a0b5ffe7cdf5c20a0be31e6d5fb3bb5b2f1077321e4ff1728` |
| `sft-code-commitpackft` | `u110.part0000.jsonl` | 2,132,868 | `3bfa334aaa6d647fa720037407f2fa351514ad92c9ee55cbdd71da32235c7f5f` |
| `sft-code-commitpackft` | `u061.part0000.jsonl` | 2,218,696 | `f033aafd0b9bc4ddb2e444694b88affb2d2d5e52b2d9e84e4876a4e2fb76659d` |
| `sft-code-commitpackft` | `u036.part0000.jsonl` | 1,705,537 | `25914a13d4c1521d59a1fb52cbf2a8aacb3e291060d8ef1bee44a66c2c308d40` |
| `sft-code-commitpackft` | `u222.part0000.jsonl` | 1,925,760 | `200629cbe1b61400dac75f57843319e2eb5d858f002a543def8b67fb680554f4` |
| `sft-code-commitpackft` | `u187.part0000.jsonl` | 1,816,201 | `eaf6b63b65a581f89d0b7a3406fac4fabc13b218bc9caa635809d71bb1c72758` |
| `sft-code-commitpackft` | `u049.part0000.jsonl` | 1,651,754 | `4ccf781501df06e23f57a9cd53db819201fa825d77bad2c8ee5379490e397c23` |
| `sft-code-commitpackft` | `u063.part0000.jsonl` | 1,795,932 | `a0114f2f55826ac7082531dbe48cb744fae9564893e06cef0b652537c87bdfda` |
| `sft-code-commitpackft` | `u258.part0000.jsonl` | 1,700,949 | `e5c995f3182d8e594636adfa3ac81c726862252ecbf9e5aadcb0360fcb4c34b7` |
| `sft-code-commitpackft` | `u011.part0000.jsonl` | 1,107,431 | `92d78063cb5fc293448d48a7b10cd10c469f7500f0e15bc50a84f520293c1e3e` |
| `sft-code-commitpackft` | `u136.part0000.jsonl` | 1,041,686 | `5d67d06d1d32b1f281e64f42e3cef07537c78e14b94345de666d0340eb682196` |
| `sft-code-commitpackft` | `u051.part0000.jsonl` | 1,032,497 | `31048ffc6ecab5478cddfe4542f4ad462001b454e038f1ce342443d37b995e32` |
| `sft-code-commitpackft` | `u040.part0000.jsonl` | 1,406,476 | `a3089e8b5c7aabb54c4f55d821b764388aff3949048bd55aa82c839b4cec9d5a` |
| `sft-code-commitpackft` | `u212.part0000.jsonl` | 1,065,506 | `92af64de9e87bdfc74689399ca16dba1c4f3c2a542797bf5462fccfe90f63a7b` |
| `sft-code-commitpackft` | `u261.part0000.jsonl` | 1,328,058 | `d13baa8bc9f56324bbf547603f71934b19247361ae97c0301e9a8f58130b61fc` |
| `sft-code-commitpackft` | `u214.part0000.jsonl` | 1,203,115 | `455c5e4a3f2d45bea4297f7e2eff35fec98ce69b1ee74f75b8f620c6c8c02520` |
| `sft-code-commitpackft` | `u069.part0000.jsonl` | 1,243,323 | `db1e607107fdfc1df0daa9a11d15dd670fd00b519dc63f6889a8ba3644799f3e` |
| `sft-code-commitpackft` | `u065.part0000.jsonl` | 968,343 | `bb2badb84db68b26773e17c1ac041747c84c38ec218e15e1b5cd64e045071a92` |
| `sft-code-commitpackft` | `u073.part0000.jsonl` | 857,635 | `d7e464a0e399e989d953a526a43082a7ca33919021cf859b247c3576cc78ad54` |
| `sft-code-commitpackft` | `u235.part0000.jsonl` | 856,851 | `167828eccdb290cd23b85d6af40a80f7b620557c1ab49f58cb8d6ec743881e0b` |
| `sft-code-commitpackft` | `u196.part0000.jsonl` | 859,034 | `867239868d295f6211d28ec03c875ec9abd750d76cf43703b4f04d4bbd4f064e` |
| `sft-code-commitpackft` | `u140.part0000.jsonl` | 1,702,222 | `90bcbafbd793b6d9745c62b6ff0503ba1f1306aa38c5f2f710c4f540cd14bf15` |
| `sft-code-commitpackft` | `u224.part0000.jsonl` | 1,346,918 | `370e4b3941817907dabf50e0fdcf94c69c85500e563cefbb49f37216645e1828` |
| `sft-code-commitpackft` | `u095.part0000.jsonl` | 719,951 | `899dd757f1e3d8779b161a989abf399eb5660cb4ed62f5028ecf527a9762b339` |
| `sft-code-commitpackft` | `u093.part0000.jsonl` | 827,362 | `503e5df24d7941ecc93884afbc78c55c64b18a35a3e95dbf95a70d8150d212f2` |
| `sft-code-commitpackft` | `u143.part0000.jsonl` | 331,307 | `c6d29a58563176ec8c37252c1dba8d652f1ee4d0b467aae2839f595cb7488d27` |
| `sft-code-commitpackft` | `u002.part0000.jsonl` | 721,612 | `e7ed73afc9246ad3949480ac8bfe4c261a08315b698c1b894381653e0ae2d67e` |
| `sft-code-commitpackft` | `u167.part0000.jsonl` | 632,683 | `606a22df3d6d2d10df70dbbdf984e8befcada6e79a35674ee3b65bedee5abf44` |
| `sft-code-commitpackft` | `u066.part0000.jsonl` | 591,111 | `47e2d842e0ce76526b11fa2a02a0dd3a4b65e7e0b3bd5c17734f68bd4294524b` |
| `sft-code-commitpackft` | `u062.part0000.jsonl` | 599,621 | `fc5eab862eebf90d996b8e29ad65513d8ba2cda74444770546cee478abcce92c` |
| `sft-code-commitpackft` | `u201.part0000.jsonl` | 524,570 | `bc12ef9d7cb4a30d11cc593b23ce9c6b7a92c8342cab754fa71fdb51c3b18433` |
| `sft-code-commitpackft` | `u242.part0000.jsonl` | 522,986 | `2f0a31eea6f263278aadbb2d95ac494af03ab2458059709d3620e8ead7f4f8e4` |
| `sft-code-commitpackft` | `u045.part0000.jsonl` | 433,330 | `e24f63abfef389be31c52210786567707556c63d5c659e22a6e8f9ba1ccede4d` |
| `sft-code-commitpackft` | `u190.part0000.jsonl` | 370,058 | `cc268fbb9121ee11de8c7d999c8ccc971478af41c21a373620af07e4f9841092` |
| `sft-code-commitpackft` | `u223.part0000.jsonl` | 427,912 | `792509ce060d9290a3cf365c6543632048c00e25e090e2446ca0b2ee2d49c0db` |
| `sft-code-commitpackft` | `u010.part0000.jsonl` | 408,542 | `5de97c2c6d04a60895d5898641303332ae1b611584ce228bf7956380a8fe7fe4` |
| `sft-code-commitpackft` | `u217.part0000.jsonl` | 362,352 | `e56ff4e8dde6a900206fdbc6bc830db02cffbd0b2eead458edf08d4b3a86ae85` |
| `sft-code-commitpackft` | `u112.part0000.jsonl` | 354,602 | `f69e40e8e71e8670945414e382634f74fa96a30b2f100900d7550fe4172fcc49` |
| `sft-code-commitpackft` | `u166.part0000.jsonl` | 182,924 | `ab5334414302eb4f5148b4a7c8a591112431f2e36b9f3e20803dc1840c957f19` |
| `sft-code-commitpackft` | `u050.part0000.jsonl` | 183,192 | `0199728565c0c425f28b6ace3d26a72c4f0fcfb92d5797de8594da7f0eff6967` |
| `sft-code-commitpackft` | `u085.part0000.jsonl` | 330,604 | `d27989261380d2842b9f1498c553189caa2fee5592cf708e4e63993f98e21fb6` |
| `sft-code-commitpackft` | `u067.part0000.jsonl` | 201,503 | `96eee3b4a895ded05bf71b6bb3a526353c69c5f96512eef548ef056f9eb97229` |
| `sft-code-commitpackft` | `u206.part0000.jsonl` | 221,582 | `e819c30489284131586c91b3dd455fb0caae6e09e01592888ac95360dabd1dcd` |
| `sft-code-commitpackft` | `u042.part0000.jsonl` | 345,800 | `3014efbf42547096cbe65bdd704e56c7b2563327c15f0e8651df369fa1e53dce` |
| `sft-code-commitpackft` | `u092.part0000.jsonl` | 320,622 | `c702064448b1e9a6b93351486e6c743888bae6136dd1f7822fbaeb677e13e5be` |
| `sft-code-commitpackft` | `u080.part0000.jsonl` | 280,536 | `ada99646f389d3d375106456b9fc4e37f76a7bbb13e334aedb3f84cc50580f92` |
| `sft-code-commitpackft` | `u075.part0000.jsonl` | 268,944 | `9265eee70957526caf664ec753fb7a73fe132643be5ace36f74671744ed38c65` |
| `sft-code-commitpackft` | `u098.part0000.jsonl` | 297,744 | `54fb701b8a414b9cd1d12db7f89c17c11624aedd6ab213f4ced9b61f379e7abf` |
| `sft-code-commitpackft` | `u195.part0000.jsonl` | 221,471 | `f82f718a58c463a32f30347714f9d242c1c4bf0d1744f728c2014cfad336c17c` |
| `sft-code-commitpackft` | `u048.part0000.jsonl` | 226,993 | `2e1bf58324dda5acabcde1266b0cd79d949931cec3efe535675029a0c598778f` |
| `sft-code-commitpackft` | `u121.part0000.jsonl` | 293,982 | `0e958d03e48fdd370c9efe0be8052fedd49c45301cf2ea5f110e6467e350123d` |
| `sft-code-commitpackft` | `u096.part0000.jsonl` | 266,834 | `fdc2a692a6c7c9a3be98922bbb4014ad019ed64cb57269651eac7726ca454b5c` |
| `sft-code-commitpackft` | `u240.part0000.jsonl` | 194,896 | `ab3b74579d16f2a832f50eaec8172db6b4ae8b4d8c5a8a5fe6f79388ac25255d` |
| `sft-code-commitpackft` | `u171.part0000.jsonl` | 260,585 | `6f9e934930c18f641f0feb8637e8f212614d0b19e428913c2d12bab98c90f504` |
| `sft-code-commitpackft` | `u179.part0000.jsonl` | 217,733 | `468401480c75de5d3796c628c798d04a26334ee2ac9dd10907b230e8a2cdf436` |
| `sft-code-commitpackft` | `u141.part0000.jsonl` | 191,789 | `a1321a4e0dbfdacc77d9be5a0773ed360c758473c5f2be5369bf2cf3d687c4dc` |
| `sft-code-commitpackft` | `u270.part0000.jsonl` | 206,104 | `d1eff7915f8dd7c0ae4373888911de84c38541fa6654688ef766266cdf26c2e0` |
| `sft-code-commitpackft` | `u237.part0000.jsonl` | 217,157 | `7397599129c20d7ac5cbfcb21647b791a64028bb2b3212cdc9bb178b778d7720` |
| `sft-code-commitpackft` | `u160.part0000.jsonl` | 119,755 | `2823f04f49b0cbdd495e5ee95573b9f8d63ef89069098e952d321c182cc87ebd` |
| `sft-code-commitpackft` | `u197.part0000.jsonl` | 216,351 | `cfbdfec59fb8cb2d3513dc9dfe996c3ebe33a22ab07699962a1a238fecd8a5ac` |
| `sft-code-commitpackft` | `u207.part0000.jsonl` | 189,903 | `bdbc7243a2bfff3f077ed0f58354cfec450a0e4b871a2c61c5c162d7f8228bee` |
| `sft-code-commitpackft` | `u198.part0000.jsonl` | 171,586 | `d8389168613bfcc938c1d056296f41d7d7b1239d6c9db7bf261fde24e3d4f66c` |
| `sft-code-commitpackft` | `u244.part0000.jsonl` | 107,793 | `8d8ded0bcb613651012446275d92d0ada3a45c272a6456702fe36e935432231d` |
| `sft-code-commitpackft` | `u014.part0000.jsonl` | 159,520 | `ab3630923ca21421c63d08ce4a6a11726c1bbf30f7248fa81c8a2699c81f2340` |
| `sft-code-commitpackft` | `u193.part0000.jsonl` | 162,417 | `c42a2fe026ad4753cbfca5e25468d7682c9af705750040b9461595639b9cd241` |
| `sft-code-commitpackft` | `u250.part0000.jsonl` | 141,499 | `b8efd302adb80394c776a29ca3d304ca9a4ee246e55c04f827e3f70871b79575` |
| `sft-code-commitpackft` | `u259.part0000.jsonl` | 117,820 | `663ef6d6f8ef7d266cf6db753faedf1321d8621fa43723b6bfc8664534947f70` |
| `sft-code-commitpackft` | `u053.part0000.jsonl` | 26,339 | `f34c191c8c3d4328945cfdecab130062470ad9905ba1a5b950e7c8850a008090` |
| `sft-code-commitpackft` | `u232.part0000.jsonl` | 124,903 | `0605a43894cecb9c0156b4d27f42f315310c775f94a32cf8431a2bede52fb75d` |
| `sft-code-commitpackft` | `u183.part0000.jsonl` | 111,645 | `ef70a40dabec62453bb504bfd256924d23bdbff329a3686a809df8135bb48b62` |
| `sft-code-commitpackft` | `u072.part0000.jsonl` | 122,524 | `3f6777a1e7bfb1af9ebe995e2a0dcecb0f9c4974d4c823b0da1bedddf9a96a48` |
| `sft-code-commitpackft` | `u102.part0000.jsonl` | 77,157 | `7e9ff294afdcb2c6f82416e0c0bf633dbdb4025092e14ab559dc9a342a00cff8` |
| `sft-code-commitpackft` | `u079.part0000.jsonl` | 114,078 | `39649d061bd2fc9c0db729bdfccfda297112c026b15726a1d193d6b0442c75cb` |
| `sft-code-commitpackft` | `u271.part0000.jsonl` | 112,310 | `74d25a4c020cfa368e79e2237271fa23bce08844c16b09cce52b390b4750ca98` |
| `sft-code-commitpackft` | `u135.part0000.jsonl` | 122,466 | `601099a07a92429b2fb3ee0b9d2a229232f2226b7d79f019a974a4c13c069711` |
| `sft-code-commitpackft` | `u001.part0000.jsonl` | 106,326 | `198af62a27f14123f883fd1c6d8b2ebc8064b9a8baf5f1bb22bc99c57115f5c7` |
| `sft-code-commitpackft` | `u255.part0000.jsonl` | 105,748 | `eb591fcca408bc3efe5b499f2f6727eb309ec9f13737f000b611a51a570fcea2` |
| `sft-code-commitpackft` | `u018.part0000.jsonl` | 76,368 | `88b5c5c23a4c72bbe2cfae262fdfa9fe192d8b36d23d74efaaad0bfe4189e093` |
| `sft-code-commitpackft` | `u122.part0000.jsonl` | 92,345 | `9f92c19bb2dd22411ee81b26a3cee8ef808f96b9f5ab35fe6fce7025914c0a52` |
| `sft-code-commitpackft` | `u032.part0000.jsonl` | 90,674 | `cbd019a440950ffafe5c35a3739f1e1e1521fb9afc742dd7fe9e4a4795d603bd` |
| `sft-code-commitpackft` | `u055.part0000.jsonl` | 80,674 | `2116e0c49adc86e7eb248504b44d42d0bd4f60fc4fa02649f7c589efd3c29be9` |
| `sft-code-commitpackft` | `u208.part0000.jsonl` | 76,292 | `ce9bb531aa091945fb7af880dbe9217abcd669e7f51e76102ce1bb44d1b31dd3` |
| `sft-code-commitpackft` | `u229.part0000.jsonl` | 83,581 | `8c617d8f6cc3a14edfce35f065e82e4fba9a859344708c9995aebeab0d8a2ab6` |
| `sft-code-commitpackft` | `u012.part0000.jsonl` | 45,499 | `2e925ce3543b52e5ba0e867d96a4e8fe11db6ab253cc18bdcf94b17242a9e0a6` |
| `sft-code-commitpackft` | `u059.part0000.jsonl` | 82,289 | `fa922e4a338026133c41ef310e10ac2a48e4905702de9f7a0b56220db937e106` |
| `sft-code-commitpackft` | `u131.part0000.jsonl` | 56,353 | `c6aa33a3f9c481b556a9ece714b3a067d3fc2e5e3c37ee2dae491df30fd61c54` |
| `sft-code-commitpackft` | `u268.part0000.jsonl` | 72,385 | `32257dabf85d30d6c6b513db4754d744fead84691ceed6a831a0d5e58d4089dc` |
| `sft-code-commitpackft` | `u175.part0000.jsonl` | 44,358 | `3c524a7fe4c0860c94b45d152321b24c82f5290b0da0b82a8de610096355d1b7` |
| `sft-code-commitpackft` | `u130.part0000.jsonl` | 56,522 | `08c58b9015bd8a63302dc23c6d8696e0a3a4a57a38ff912e01e366ba95dcda68` |
| `sft-code-commitpackft` | `u148.part0000.jsonl` | 66,788 | `53c350efa4b4bc2af53c2e94c551913619a3c9b017db05965df9ef20d8e2324a` |
| `sft-code-commitpackft` | `u226.part0000.jsonl` | 70,681 | `54fe9be675ef414d222d9e621365c0d22f8b68cefb5cf9b730b471e52aa28fe0` |
| `sft-code-commitpackft` | `u239.part0000.jsonl` | 64,080 | `c6863055d00a9d45bc8282df6fa6920c013e2b74234e1d5e05a4d5c07b7164b2` |
| `sft-code-commitpackft` | `u245.part0000.jsonl` | 54,838 | `5c60caea433fe1ce9b2f2f76366a0c2d79bf5472166994e6766b16140fc7b252` |
| `sft-code-commitpackft` | `u117.part0000.jsonl` | 62,096 | `6529b000030b9264630fa2c3b15c044ed1c96a46708646192393364becc91738` |
| `sft-code-commitpackft` | `u086.part0000.jsonl` | 58,921 | `ab2b328df2a4d8fc9cf356221513cae8991677a80a98481142dac8db21409354` |
| `sft-code-commitpackft` | `u188.part0000.jsonl` | 59,927 | `a2aa73c78d0a72d9d6aa745571cda21f6a557e166937494bfbfd119ac63e89ae` |
| `sft-code-commitpackft` | `u047.part0000.jsonl` | 51,660 | `1964fca0b9016f36b08e8355dcd1cbec7bfa786212f788a7b188cda506a1d31e` |
| `sft-code-commitpackft` | `u084.part0000.jsonl` | 51,166 | `de9777f3c89fb0ac765212835d1477ba71cd43d41e1a2a25fbce1ef0b34e725d` |
| `sft-code-commitpackft` | `u106.part0000.jsonl` | 37,564 | `7ac359a36655d867a6df9763f64b3bc08aaf0162f6edcb562a76ba16e9cbeb5b` |
| `sft-code-commitpackft` | `u006.part0000.jsonl` | 55,762 | `26000337b7fcdcc42bb8404625f53ecdc7bbcb4b6c584bed0e184c567dd597ce` |
| `sft-code-commitpackft` | `u164.part0000.jsonl` | 29,468 | `486078c3e3aa71e7218d76dd4a45a5a04b7ebe3b63c5375a0bd3875af95e7d4a` |
| `sft-code-commitpackft` | `u138.part0000.jsonl` | 47,407 | `0f834658f073348ac170854b5e196ce3abaa9c4407f5725bcfd6171810df5362` |
| `sft-code-commitpackft` | `u078.part0000.jsonl` | 26,596 | `7c707e7f3b9ed84aa2de51aaf91a1d7a5e46b1a4734791eebb636d8d7ca88392` |
| `sft-code-commitpackft` | `u262.part0000.jsonl` | 12,518 | `cd28e24725a942c709df0a1418fdd8a54b9a82518e95f3f4a65612b2e17655ae` |
| `sft-code-commitpackft` | `u111.part0000.jsonl` | 23,623 | `13429189cb706a692227cfabdbf35f5ca6f5b7266b0306cf043593f1431e11ba` |
| `sft-code-commitpackft` | `u133.part0000.jsonl` | 39,990 | `57f7ea55306dcd81f740ab65f951f2e9696819ec8971a161cda7ec55032086ee` |
| `sft-code-commitpackft` | `u173.part0000.jsonl` | 41,347 | `d9bd944cae94307c954db55fe14cfce16f53f8fdeab79c907bd9636c30ef0d5d` |
| `sft-code-commitpackft` | `u169.part0000.jsonl` | 34,406 | `d8b5c5e7d124198c26d448fc8167850b24d32325d4230ce53f38764497f49a01` |
| `sft-code-commitpackft` | `u038.part0000.jsonl` | 42,577 | `d4841999edade55b42b48afc649e3ca72a0d91b6eb10a041320d931c4ffc0179` |
| `sft-code-commitpackft` | `u247.part0000.jsonl` | 37,027 | `5410bee9286959e4daf9b1e1f51b26ad7a4c1799e6cd3d33e239d334d9719ee2` |
| `sft-code-commitpackft` | `u176.part0000.jsonl` | 38,828 | `c2ec5e89e8f4a814bbeb1eb29cf60ca8573ecf64edc80b1d79f37f656f126911` |
| `sft-code-commitpackft` | `u170.part0000.jsonl` | 39,362 | `fa981853a9f21318d4ac7ff7367f37a05d028f28d54952accc999b93488eac7c` |
| `sft-code-commitpackft` | `u184.part0000.jsonl` | 33,894 | `20af1f33e772a1506149dfb80461b3628e9432f29a290350caed99765d977967` |
| `sft-code-commitpackft` | `u228.part0000.jsonl` | 37,006 | `6b9d53e10bf2c6352f90e17bf216761f0afc50d60dc526eb9ea9b3f53dd4ac7d` |
| `sft-code-commitpackft` | `u168.part0000.jsonl` | 33,282 | `77eafeae3b020bc4b89d285c2b95a18ba0b7ace0bf2dacf8ad2607af4be34876` |
| `sft-code-commitpackft` | `u033.part0000.jsonl` | 26,703 | `ce4ee095a0f4c3849627b8f9c7d3d2dc1bba746fdf90d49e492212a71f3e57ec` |
| `sft-code-commitpackft` | `u108.part0000.jsonl` | 34,698 | `950943b569febf6ffcf22776b199aa41bb230f6b4633fa0133e340af3d35e720` |
| `sft-code-commitpackft` | `u150.part0000.jsonl` | 28,636 | `d1b16aaa070be1edad4b5af05bd49b237621dfffa6c8eba3ca2ef18cf9c5aa4c` |
| `sft-code-commitpackft` | `u008.part0000.jsonl` | 34,534 | `b90db74fd2402ef1d056de4a2ead87c90175151a159467c69df4e3707e873ec1` |
| `sft-code-commitpackft` | `u074.part0000.jsonl` | 11,452 | `d1164d80169fb239610de0552074664b6d4cb6095121d0eb670db3f9dfa18af8` |
| `sft-code-commitpackft` | `u016.part0000.jsonl` | 22,150 | `c9eefc45f2c07b02857825b685b050ee33327468965b9252623c47d4cdf8d2be` |
| `sft-code-commitpackft` | `u137.part0000.jsonl` | 25,229 | `fa28e58c6787c2a94e894c7da20f4d8446121d76cd8c82e47ba7a2f187f44b08` |
| `sft-code-commitpackft` | `u151.part0000.jsonl` | 30,655 | `746168aa48f03599005e872a2486410a931bd85e2fcebe305e70ec6a45246e31` |
| `sft-code-commitpackft` | `u052.part0000.jsonl` | 29,191 | `fb5e8c7288cc6438a16b0079941ce7388530fd2f2a9ea8d723a6c9cb0eda6f23` |
| `sft-code-commitpackft` | `u030.part0000.jsonl` | 16,244 | `a234e057a5d3043fd9e5bcb4d4b197f2483235128af2d590295562f2bd6966e7` |
| `sft-code-commitpackft` | `u101.part0000.jsonl` | 21,248 | `1d512da86f7bb8b8d99c0cdd5ec02800b9bf19aab6794537b6bd926ccaa7bdef` |
| `sft-code-commitpackft` | `u256.part0000.jsonl` | 24,558 | `5ba37d31235a8cd2f0dc2d317a4300088777a2c5dce3447d425ed74ddfdbd354` |
| `sft-code-commitpackft` | `u004.part0000.jsonl` | 26,593 | `3f57f049ed32a7d748b6195e5ab44639bae06f170b30c5486f1b418dd758bfc6` |
| `sft-code-commitpackft` | `u094.part0000.jsonl` | 21,925 | `fe7e9787cd24f1da66cc79e912130280d0dac69d52387534266b4ae9392acfdb` |
| `sft-code-commitpackft` | `u076.part0000.jsonl` | 19,576 | `4827b83ade8181e4efacb1bcdec449559d76e402c17d3a807a62bbbdd0a957f5` |
| `sft-code-commitpackft` | `u083.part0000.jsonl` | 22,447 | `b9dbd05701134549ae68d7c31ee2c8406664fb542168da10da404106914bc75e` |
| `sft-code-commitpackft` | `u081.part0000.jsonl` | 21,958 | `2ef3e4de038f09ee1d75b7fcb63fcf24ef21c98bdda78c13bf1dfe490751de3a` |
| `sft-code-commitpackft` | `u161.part0000.jsonl` | 20,981 | `f018720bc24e599e0760db030385328408659cdea0007acf0d122658f45a5c56` |
| `sft-code-commitpackft` | `u200.part0000.jsonl` | 21,109 | `75172edd869b98c2b61538acf0aa5c1ff5f5d4516f798d256e4adc4968489b76` |
| `sft-code-commitpackft` | `u100.part0000.jsonl` | 20,983 | `a7ba80fc4e1e65a314e42efd8b086bb5e537f7c7ba5cfde3201251690fd859d5` |
| `sft-code-commitpackft` | `u172.part0000.jsonl` | 17,554 | `f161c3a9dd636c65952c8e58ec3bc9affd537c6d4f19603c7615fbe6f93ee476` |
| `sft-code-commitpackft` | `u181.part0000.jsonl` | 17,733 | `833596862b164d6578c0c44a47fd297eda4fed0ecc1280e202610ccc0d418ac1` |
| `sft-code-commitpackft` | `u013.part0000.jsonl` | 16,144 | `878cbe11366510bbad84a654bd79f721a58577695cd4720c902d24b534b84086` |
| `sft-code-commitpackft` | `u017.part0000.jsonl` | 18,743 | `bbaf0c308b447be4499d4ce4de9d383f39fa2ed9d067bd6a2cb44ae258d0658e` |
| `sft-code-commitpackft` | `u274.part0000.jsonl` | 15,993 | `1cc2463edc6c2f79cd0cff892fcd08cd3c9d77f790d3bad6eeb5dfc569709473` |
| `sft-code-commitpackft` | `u269.part0000.jsonl` | 11,823 | `50c193286ee01713f50b7a1c6c4e40222399741caf1298fec4081273575276d6` |
| `sft-code-commitpackft` | `u154.part0000.jsonl` | 17,793 | `58500ab9f67da1d431c3f039630af0c5d6306fa5e977117946f68ffedb1d01af` |
| `sft-code-commitpackft` | `u068.part0000.jsonl` | 17,574 | `d44180252913a53471205b551e496bab1f20c0ee8ff6e14c7a94c394235c1aef` |
| `sft-code-commitpackft` | `u254.part0000.jsonl` | 17,384 | `0f0aca004eaf0d0cdced0d09787f703e913bb01ba15d80b575082b73992d160e` |
| `sft-code-commitpackft` | `u233.part0000.jsonl` | 15,047 | `469ec8786a6cb56e2a43c45b96a61d54cd118ca85e226a46414b7ab9fba17902` |
| `sft-code-commitpackft` | `u039.part0000.jsonl` | 15,635 | `59bf3edc68b853fc459dfac61ad95c28a094411531e85e9b98ca140d2a7adc40` |
| `sft-code-commitpackft` | `u134.part0000.jsonl` | 10,085 | `e9d29e2f4c95922b204a5ccc8defe5834fdf47479b39241c695e77b0d2fadcb6` |
| `sft-code-commitpackft` | `u260.part0000.jsonl` | 15,343 | `08bbb25959261162d049e710a32c2649c4f1f1297f53dc7172a523b14a1284c9` |
| `sft-code-commitpackft` | `u185.part0000.jsonl` | 15,035 | `55fe40769e54fe2ee621e10c0f444f27f479497b043cb9f43dafd272bf5e62ae` |
| `sft-code-commitpackft` | `u218.part0000.jsonl` | 15,001 | `5c175bf8080a82bb3e0264e17b200bc487f297b3e44d3b80b6d37dd1186f21da` |
| `sft-code-commitpackft` | `u241.part0000.jsonl` | 13,233 | `3da63cf12affe0cb85b1009b4f9040ed0c8106d5e87bcfae279e9e68db3f4f65` |
| `sft-code-commitpackft` | `u003.part0000.jsonl` | 13,934 | `0a618b85130aa56c2292a0f6f587af171b30342a01d39f01f98cf737aa4daee6` |
| `sft-code-commitpackft` | `u064.part0000.jsonl` | 10,796 | `3756c096beb0c051cb234be9870930e32ce818e0f4646fb6f026b36a4b30a7e5` |
| `sft-code-commitpackft` | `u125.part0000.jsonl` | 11,683 | `68d60c64fee255093a92b4f2f36afc2b83447c2c1bb715dc46e72de1cf6ed186` |
| `sft-code-commitpackft` | `u007.part0000.jsonl` | 11,161 | `086f62edc8496363730c4dde4339f53f656261dfa969486c264deeb933b993f7` |
| `sft-code-commitpackft` | `u128.part0000.jsonl` | 11,225 | `4e9e87ec227f3c51bcc8a03adeb9185c9b9b0a6f227e916fb88c9d8a911867ba` |
| `sft-code-commitpackft` | `u153.part0000.jsonl` | 10,882 | `ef296ae1dccecd0982369c3a0598a3f278175ecb4dd61c0fb306d06da7a7092b` |
| `sft-code-commitpackft` | `u192.part0000.jsonl` | 9,279 | `cd96bcebd5c74364130bd7be34d75f51f47163ff8581edfe858942b8cac3d420` |
| `sft-code-commitpackft` | `u257.part0000.jsonl` | 10,741 | `c00ba643b8b1b3b56562e944667ae633104e53f4dd86f01d8e19fc2c731d2ed3` |
| `sft-code-commitpackft` | `u156.part0000.jsonl` | 10,150 | `f3adf2d2836075486f86cc694d57daeb5a28b06dfef68ccfc2a26e4e09da26f6` |
| `sft-code-commitpackft` | `u182.part0000.jsonl` | 10,494 | `78176d2a8de46d3f4cb536d439a77c6ca281b8be9e52406f2493bc285113587e` |
| `sft-code-commitpackft` | `u124.part0000.jsonl` | 9,701 | `856a3dd4fada0519630d3e083fedabf88d3653742cd00c88f2c107aabc74aa5b` |
| `sft-code-commitpackft` | `u119.part0000.jsonl` | 9,008 | `b1d45c2a31730d02d963ab72cecf59c13198c921dcd2caefc17cce0b1860b638` |
| `sft-code-commitpackft` | `u204.part0000.jsonl` | 9,285 | `4a2e2edcf6a0693546f5c91c3e256a760abc3e832ee31f6ceca4ea791a4280af` |
| `sft-code-commitpackft` | `u126.part0000.jsonl` | 2,355 | `f29b2ad7d826ccb8ebacedc2375d8e4549d4290241dd1843664c164ce1466b26` |
| `sft-code-commitpackft` | `u275.part0000.jsonl` | 6,731 | `4faa97908d235d7e0aa6bd99bcd545337efe835d2307f897c079583a43aff8c5` |
| `sft-code-commitpackft` | `u267.part0000.jsonl` | 7,540 | `d574486aa4d9a23644549f161644cacb6e20a54729d3012bda1ce5da4cb5a2a5` |
| `sft-code-commitpackft` | `u149.part0000.jsonl` | 8,125 | `838c77b3083d98f1da2effffa5852e8eb157c1415226e978c20df6f3e926ef21` |
| `sft-code-commitpackft` | `u077.part0000.jsonl` | 8,063 | `6a5dc1749006253b4d24214c5d0baab08dde2dd19a49e3bff56b2a2870f2dc5c` |
| `sft-code-commitpackft` | `u157.part0000.jsonl` | 7,966 | `fbe3f309341a4244a4ac3cce0fa70576db406a28e14511474cf3c39ff1f56936` |
| `sft-code-commitpackft` | `u162.part0000.jsonl` | 5,539 | `748b7b2be8a990ddb4f4b6839721123e34e5f3db7cfa8d667948a7ca9aa5ba5b` |
| `sft-code-commitpackft` | `u146.part0000.jsonl` | 4,413 | `440c7960392ce0b20dd6d6e701db8071b4784bbd7dd89f05f3915b57ec591635` |
| `sft-code-commitpackft` | `u252.part0000.jsonl` | 5,632 | `e5813a8b9aa22f47513072b7590b3bb781819a5946027ca5da8eb7ec6bf7d1ec` |
| `sft-code-commitpackft` | `u276.part0000.jsonl` | 7,025 | `ee85cdc0da7993ca0518c86b3c99af01d379f60bdce8f503a16df52d1bacc8e8` |
| `sft-code-commitpackft` | `u234.part0000.jsonl` | 6,743 | `29ec4fa1810e6009de1335d327c7476e675752a55a67c132e53303ed538b65a2` |
| `sft-code-commitpackft` | `u199.part0000.jsonl` | 7,329 | `27add7196549e5efa14673b93bf79f0a1b41c606bc0fa65fda340d412ae4aa03` |
| `sft-code-commitpackft` | `u118.part0000.jsonl` | 6,839 | `fc890af103c3b46dc14be186b7a7b60291f6ae115347c9e484ccd9f53ab5be44` |
| `sft-code-commitpackft` | `u031.part0000.jsonl` | 7,131 | `0d8451151d41ef6726bf17868732b74bb91385f249164721585aa6ad0b91b46f` |
| `sft-code-commitpackft` | `u023.part0000.jsonl` | 6,649 | `866ba569a55f3d1c5416ee39c8713b52a5786be9881badce894c0c4fa9019229` |
| `sft-code-commitpackft` | `u129.part0000.jsonl` | 6,710 | `1a94e6636c01a1e831e7c76a6b601fe2bfb1354bb8994eae4f0d3f5af1f96de0` |
| `sft-code-commitpackft` | `u272.part0000.jsonl` | 6,683 | `e6cbdb3c7150afd61a6e266dd2e8fc29fdd9783b4a7581d0cabe8c771eec079f` |
| `sft-code-commitpackft` | `u024.part0000.jsonl` | 6,408 | `6afe3ca9ecc445e40929c46483246a70ea7262c3106bb4218cb8bc3d7ce25dc1` |
| `sft-code-commitpackft` | `u058.part0000.jsonl` | 5,407 | `9aa284f27f505984b9d7fbf08e420111e86272a8d1d938ee4ad8b58be575f9d2` |
| `sft-code-commitpackft` | `u231.part0000.jsonl` | 6,218 | `ecf24c69d593b1145f6dfbfc30f6df721849f824f99b184b99557dfded7f1929` |
| `sft-code-commitpackft` | `u264.part0000.jsonl` | 6,096 | `530d2fe209825e449fe09b9b83242fbe0ed920f5e3c1edfafa37144981712b97` |
| `sft-code-commitpackft` | `u139.part0000.jsonl` | 5,766 | `1d93efa02c6f008ed17400c81c71952ba9c05248e7a9b77760333416c1efcaf1` |
| `sft-code-commitpackft` | `u056.part0000.jsonl` | 6,146 | `8e7d2de1879997a35196ca297ce697aa8dfec4bd6295efaa71bc99507c9083dd` |
| `sft-code-commitpackft` | `u060.part0000.jsonl` | 6,200 | `93ecd6949ece6b4c44406d26474a481fa2ab2068a27a122b26057f67477f5542` |
| `sft-code-commitpackft` | `u186.part0000.jsonl` | 5,779 | `9e86be835b5af61fa126a5d5f4cd57ad31d66980c643d9967107c18faef2cfac` |
| `sft-code-commitpackft` | `u263.part0000.jsonl` | 5,759 | `d34afd2ba3d778780b246617e55da076acce24301acf4bc1e11bc8d1d10ea99d` |
| `sft-code-commitpackft` | `u165.part0000.jsonl` | 4,720 | `4f0bd1e415eda8f1c5bc8945e6c7dab241362037477133a3918e5269ca94a8ff` |
| `sft-code-commitpackft` | `u041.part0000.jsonl` | 4,859 | `628fa755aacf7f3b93293cc58f9f1e720bdcc202bfd8f780922a5e94e44601e3` |
| `sft-code-commitpackft` | `u227.part0000.jsonl` | 5,300 | `ed441c995b7f8f51c63a5d7319ca78d6e4ed656909938255b2404090455843ce` |
| `sft-code-commitpackft` | `u107.part0000.jsonl` | 5,129 | `2c22525b7dec6eead3adc0ac4207b43acd3fb9728da22ab076600d002fc43406` |
| `sft-code-commitpackft` | `u221.part0000.jsonl` | 4,855 | `224d8a9ec45f21927c7a01cb77ef996a4bfd22ea8bb1579df99cd58ab7b5da65` |
| `sft-code-commitpackft` | `u070.part0000.jsonl` | 3,675 | `fad31309687bb70efc8c9885df05014a78eeac85a7efd9d2a31acc1bd31c8bc6` |
| `sft-code-commitpackft` | `u043.part0000.jsonl` | 3,322 | `dc07c0f8d9e8bc5c76b95e6c3d276ce6a34e23d96981e309249f5e42cdb7f33c` |
| `sft-code-commitpackft` | `u005.part0000.jsonl` | 4,900 | `e46a0c4d301f6e5e8a7a7e3bca0f378b6e314ffb4912c5fe6fb79e20afd82640` |
| `sft-code-commitpackft` | `u057.part0000.jsonl` | 3,595 | `f19adab651bd64cbd96b8545ef602fefee90c0afc0df47e70751116f04b7fe7b` |
| `sft-code-commitpackft` | `u025.part0000.jsonl` | 4,607 | `eff332bd9f2f0fb4b87590448ef5e4f21f2e5aa4dee9a4bac7d5928bcc1a3aed` |
| `sft-code-commitpackft` | `u029.part0000.jsonl` | 3,875 | `54b0c439b8231d1588374cccaf5abee53083496c10ec5cfcf2418a4eca10df31` |
| `sft-code-commitpackft` | `u159.part0000.jsonl` | 4,049 | `045da7751b9327163a2c4f07d7d09829e5126aef5cf24b74e1875c7a136c10bf` |
| `sft-code-commitpackft` | `u177.part0000.jsonl` | 3,880 | `1d8992baaf2066c49d3fd3f2043acfd97dcffdec88cafae4d81577e9da11fa2e` |
| `sft-code-commitpackft` | `u155.part0000.jsonl` | 3,711 | `edba64af4396f819c6a6d2726f0cbdf4938e5dfaffe336ba64164b81b23f17ea` |
| `sft-code-commitpackft` | `u236.part0000.jsonl` | 3,480 | `ad01854c6e1a79815f82e711276e7392f2b69b0043499a346476995515160a91` |
| `sft-code-commitpackft` | `u071.part0000.jsonl` | 3,245 | `c8d4a31405d9d373bc1a383f5b01c83a4f5b17991566c235d3d078fede3f7059` |
| `sft-code-commitpackft` | `u202.part0000.jsonl` | 3,254 | `611cefc0777f72d8f4e3e8401836e3407de8cf300ed2c1b4c48f6c431a9d6af7` |
| `sft-code-commitpackft` | `u022.part0000.jsonl` | 3,229 | `324be4caf6c18da5cac83f8fc9ed6fa1236fd38ec19349ddaf61ca9406a551c1` |
| `sft-code-commitpackft` | `u253.part0000.jsonl` | 2,915 | `77d8a59473026aba56e796af4732dc824f95cfce6e22ded7d1f724235ff31d5d` |
| `sft-code-commitpackft` | `u109.part0000.jsonl` | 2,887 | `ee1af6fe5ffda72977fcc7b0d36795f191d0ba438080fdf4f7f9211fcb9138a9` |
| `sft-code-commitpackft` | `u144.part0000.jsonl` | 3,032 | `ddffe3339bc9aa478faf1a9bac7acde8323cb84817e44d3d0340e67325ea31cf` |
| `sft-code-commitpackft` | `u203.part0000.jsonl` | 3,035 | `012e669a6646d02c0cd3c9509e0ef713eed562af495fc31ae5c7f4b063606f5d` |
| `sft-code-commitpackft` | `u000.part0000.jsonl` | 3,069 | `22ff06ff47626113e9be285d6e4aee051d6da944886134297b314b16ba165b83` |
| `sft-code-commitpackft` | `u266.part0000.jsonl` | 2,711 | `45d485c566364e9a6979f49fc5d71f448de66d151beddad227128bbb2c928650` |
| `sft-code-commitpackft` | `u103.part0000.jsonl` | 2,649 | `e395af1f7cfd9c60d23faafc02f9430554f580ecf59968c589eca1bae5e157e0` |
| `sft-code-commitpackft` | `u211.part0000.jsonl` | 2,707 | `8244476dede6cb68dda702a10aadacbba6fd76b3d2fafb5be66580060a155b6b` |
| `sft-code-commitpackft` | `u225.part0000.jsonl` | 2,375 | `f91ce37adaceebcf77adaccb274bac676c1ee227e21fa2595198cc607ec8ee83` |
| `sft-code-commitpackft` | `u189.part0000.jsonl` | 2,491 | `d4473023b607fba3fcc04c4c56689f399187afe88ec85dcb41f9858a59db84d8` |
| `sft-code-commitpackft` | `u174.part0000.jsonl` | 1,294 | `c8920a8713c745778b7292e4deacc6b947d064ad05c0fe9f1a32acc9bf77598c` |
| `sft-code-commitpackft` | `u132.part0000.jsonl` | 2,547 | `8978c95a5222fe71fc7a4689cb8abae7d905ea72143018f79619c654d276720a` |
| `sft-code-commitpackft` | `u104.part0000.jsonl` | 2,561 | `d6dc4e936eff200314ee0f088c6162fb594c0fd888b2ede5f9479655ecccebd0` |
| `sft-code-commitpackft` | `u054.part0000.jsonl` | 2,104 | `bd9c0f8f5c535ee0ecfd8beac8ba1f00f8ef4acf6e639f8a038903d7b8e85d73` |
| `sft-code-commitpackft` | `u115.part0000.jsonl` | 2,458 | `8875e4925ada3735affa488a5dd7f4accc99b4adec6211edd8adde012fc57cf2` |
| `sft-code-commitpackft` | `u015.part0000.jsonl` | 1,922 | `364e395b9a317b49c653ac008b7a354cffdab572e94fb59cee84a1d3bf777a2d` |
| `sft-code-commitpackft` | `u009.part0000.jsonl` | 1,939 | `2d934a43c5478d001989158c6c54cd6fb5b0edfb0234dfd73f2f7688c226827d` |
| `sft-code-commitpackft` | `u034.part0000.jsonl` | 1,665 | `86568c0eece0f9b0d242fb204c4bafb751b01858e8715af84e49c727612da534` |
| `sft-code-commitpackft` | `u213.part0000.jsonl` | 1,872 | `233a5ef7aaaddf4ddd7ffc0bb914a165935eed0b20d22fae14618c24659a884a` |
| `sft-code-commitpackft` | `u147.part0000.jsonl` | 1,207 | `e7b6781db5052c70f8401c7a5cfc85a87712856053aff0e47f38158ffa40c37f` |
| `sft-code-commitpackft` | `u021.part0000.jsonl` | 1,581 | `22c2c4e380424a54ee96ecf43060a9df64f40f35ad8cae358644768c8453bfba` |
| `sft-code-commitpackft` | `u152.part0000.jsonl` | 1,013 | `b7754e3030ed1ba39578739a88e3415bb959cf8e8649f234a437dfb0e4e05afe` |
| `sft-code-commitpackft` | `u216.part0000.jsonl` | 699 | `8633ea7ef86c6382f63c15998f29db7a9a3ba97ad3d780b7771986b149f88ccd` |
| `sft-code-commitpackft` | `u158.part0000.jsonl` | 1,072 | `e471de4abc2782b00ca38c1047e032f87052eb88415fb49a40d0c7c9a8fd8415` |
| `sft-code-commitpackft` | `u090.part0000.jsonl` | 723 | `38bd8bf60acda289740040cd80a5879b6708a629428bb5390ee6c55def1fc53e` |
| `sft-code-commitpackft` | `u191.part0000.jsonl` | 521 | `b3e4c0030e706baf40c530cd7d0554cb7404a2ac1ebcbf76f12f99a491fbf597` |
| `sft-code-nemotron-cascade-swe` | `u002.part0000.jsonl` | 300,009,836 | `0d0c80952234abc2c59a6b7ecf2a90a66a079228356ca9e7978e560219fa456d` |
| `sft-code-nemotron-cascade-swe` | `u002.part0001.jsonl` | 300,007,682 | `c2d6152f5a733e22fde4308b0b4a4a8e65d37bae48d01e39a7b7c793af57cd6d` |
| `sft-code-nemotron-cascade-swe` | `u002.part0002.jsonl` | 256,322,858 | `565853dc9e9142d21e5c7a16ff06394824d4d15860edb4a9116eb1b8629b9eb3` |
| `sft-code-nemotron-cascade-swe` | `u001.part0000.jsonl` | 104,364,595 | `38bd5b66a1f59a8d292619289bff0156c1fc0240a6d2773e95e749f95a04a8b3` |
| `sft-code-nemotron-cascade-swe` | `u000.part0000.jsonl` | 197,145,483 | `e8031c2d93210312915dab02f28038a5da1b03c43eb6c28acda0cef714784ec7` |
| `sft-code-nemotron-cuda` | `u000.part0000.jsonl` | 82,201,989 | `a1510e4cd669942dec8560d2078a65174bfb8aaa839aed992e19ceb2e399b4a2` |
| `sft-code-nemotron-opencode` | `u000.part0000.jsonl` | 300,027,436 | `f199e01ab57e50834def8797c7deaf062bda3d13a987a9e77874d8b9b5b942fc` |
| `sft-code-nemotron-opencode` | `u000.part0001.jsonl` | 300,003,280 | `a4fde85ca5b3322f13233cc755bdcf375449d9bbfdb0a00c3715f97deeae1b3f` |
| `sft-code-nemotron-opencode` | `u000.part0002.jsonl` | 300,055,130 | `a4237a852a0f63d9c7db7ecba7b114b3c934e052e64111e03a1954f83e889489` |
| `sft-code-nemotron-opencode` | `u000.part0003.jsonl` | 300,142,037 | `14a55f5b32c65d4175fc242afafb78259c588d25ecf5f085831ce63b08cfefdb` |
| `sft-code-nemotron-opencode` | `u000.part0004.jsonl` | 300,107,147 | `f5b7ba091f7d8a132d3420288256429ecc8e3f31353c1f6025c1c754ac8bf931` |
| `sft-code-nemotron-opencode` | `u000.part0005.jsonl` | 300,042,014 | `8ecd0529c3dca75acd5c16d80364910f46dbdb4bf195d92aae5710ce1c82d560` |
| `sft-code-nemotron-opencode` | `u000.part0006.jsonl` | 300,023,240 | `48f1d8edc45534db459f74fc64ddd44c40aafb832517652a73bcfd22f7564f53` |
| `sft-code-nemotron-opencode` | `u000.part0007.jsonl` | 300,055,840 | `dac3f0d1f5e32502aaf9bb2b0a90c6980520a1dcd2c76345d7bbf37220452b81` |
| `sft-code-nemotron-opencode` | `u000.part0008.jsonl` | 300,006,626 | `079672017395652515c59862297a7b3eadf570bf77402845e0cb0698aa31adc4` |
| `sft-code-nemotron-opencode` | `u000.part0009.jsonl` | 300,049,132 | `c012434addd2fbf5ed430e4fc82e4466ff404498edbb802aba80cb41f45c7673` |
| `sft-code-nemotron-opencode` | `u000.part0010.jsonl` | 300,009,665 | `d6bc1a5ef7952d4747afaec7df0c7c558407535352cde7361bcd710be87427d3` |
| `sft-code-nemotron-opencode` | `u000.part0011.jsonl` | 300,061,542 | `7fcbdfaacc0e51cc6d7ab62b54ccc2ca9e8760b54a1f322dab5b037eb6ad5a72` |
| `sft-code-nemotron-opencode` | `u000.part0012.jsonl` | 300,180,450 | `0a95ac019c14f3187cc7efca02dce59890a94e2fb40361892653a0c4f5577f7e` |
| `sft-code-nemotron-opencode` | `u000.part0013.jsonl` | 300,002,540 | `049188c4b5ad3b05d7807480498cb11e343b5a7e5cb6f2e1c9f0c798ef773512` |
| `sft-code-nemotron-opencode` | `u000.part0014.jsonl` | 300,114,273 | `e69f30651e4a99128c034f26830e5fe9580013e7bd8e09891f85ca0f67958ed1` |
| `sft-code-nemotron-opencode` | `u000.part0015.jsonl` | 300,033,847 | `c7e35dc81fcea3f8a3e966466a985dcd043d89d9970bda8520c809c62e83d8a7` |
| `sft-code-nemotron-opencode` | `u000.part0016.jsonl` | 300,012,474 | `d89c6666fa5cef7de819890a21cfa45ff90ddefe4a18ea13f1ffd5c0e82e18b1` |
| `sft-code-nemotron-opencode` | `u000.part0017.jsonl` | 300,037,260 | `d51c415a6240072ea57664c86d81f60fc1e19e8c2f6d9a7000d02c0c7732bd32` |
| `sft-code-nemotron-opencode` | `u000.part0018.jsonl` | 300,136,923 | `780a321855b49a543424510e0e5339b66d3769a33ac76a30535e5b42b03187f7` |
| `sft-code-nemotron-opencode` | `u000.part0019.jsonl` | 300,084,880 | `860ae3a0df4a3ecf64eb720e45e4f7927a1f07e9ee62d3f1321f20e01ea97e53` |
| `sft-code-nemotron-opencode` | `u000.part0020.jsonl` | 247,859,056 | `f402b34105e68b9bcfa5e12edee42f4f3f1cc16cde12f975493852e5a224b067` |
| `sft-code-nemotron-terminal` | `u000.part0000.jsonl` | 300,057,704 | `d61b2e84f054723dd3e0eaa994a361decd2b4726d934bef06ae9ec6f10b6d4bd` |
| `sft-code-nemotron-terminal` | `u000.part0001.jsonl` | 300,071,409 | `b1026036751126ea5e78142c0bfc5f7f471bdfc69e5e520f3b40e053ebd04175` |
| `sft-code-nemotron-terminal` | `u000.part0002.jsonl` | 300,062,755 | `eb1369d2b3d5c97f94b774d5765c185fc97f069ab07321d669e5c2628fccdc68` |
| `sft-code-nemotron-terminal` | `u000.part0003.jsonl` | 300,032,688 | `ada81b158c2412c70efec4a1eab2332c9c829008144a26889d4f7b1cb41546fa` |
| `sft-code-nemotron-terminal` | `u000.part0004.jsonl` | 300,021,361 | `db2e2fb0c5f6863312b90ed84c58838c80e39c2c1744f887ce96f68467afab6b` |
| `sft-code-nemotron-terminal` | `u000.part0005.jsonl` | 300,036,322 | `6c648b01d296d31ee9c4d3cc0338e0a8020825f6ef589beb8c01a53ace1cfa6d` |
| `sft-code-nemotron-terminal` | `u000.part0006.jsonl` | 300,023,076 | `d84dc1cb0dd2d545aa601207d7585f69960e7bdf8ec06eeba16f637f28d3ccce` |
| `sft-code-nemotron-terminal` | `u000.part0007.jsonl` | 131,231,425 | `fd6c7247d0f50c35485034c4b59758205afec961a0af39a6d63a7d143093544f` |
| `sft-code-swe-rebench-openhands` | `u000.part0000.jsonl` | 300,039,104 | `2c13b39b39babfa3cd4361f9e26a646f678ed03c0da6d1a848548b926b006109` |
| `sft-code-swe-rebench-openhands` | `u000.part0001.jsonl` | 300,043,990 | `1da43c01fdcac75a514072d4fa0a5172c899be266b7ceb50003cfe0a97695415` |
| `sft-code-swe-rebench-openhands` | `u000.part0002.jsonl` | 300,138,888 | `92aa33896135626c5185f782129d6625aedb744dd174b61006409e56d399e1e8` |
| `sft-code-swe-rebench-openhands` | `u000.part0003.jsonl` | 300,168,219 | `dc85407f37bc80a7eec417dc10b9d6c13bf6f2d2b18a99975075b3c27da91ab8` |
| `sft-code-swe-rebench-openhands` | `u000.part0004.jsonl` | 300,023,506 | `251730baa944b862a690efd1aa4a7ccb98c9afdea7b07875d972a7072fccb361` |
| `sft-code-swe-rebench-openhands` | `u000.part0005.jsonl` | 300,144,417 | `d35381e0735b58f3345469d8106954dea137fde5f388b11d7f7b107f8c1bd743` |
| `sft-code-swe-rebench-openhands` | `u000.part0006.jsonl` | 300,226,881 | `a31fcd3fba340517ff3a6564b23d9e2b90fb030454002866b2c7162f21b8b565` |
| `sft-code-swe-rebench-openhands` | `u000.part0007.jsonl` | 300,042,641 | `ba805725ede461fe6fc8a0ca0c186a68d247c6a132a23713ab7d2431f2c50edc` |
| `sft-code-swe-rebench-openhands` | `u000.part0008.jsonl` | 300,049,508 | `b32a96048bda918f4a90e9cb7341dadc291332741f1a30dbcb1c378070937534` |
| `sft-code-swe-rebench-openhands` | `u000.part0009.jsonl` | 300,256,520 | `f6d4884d88ad64ba06c9296c1bbf3f9e12df042fb1d1f6d3234a8a90bd6ffcc3` |
| `sft-code-swe-rebench-openhands` | `u000.part0010.jsonl` | 300,149,970 | `2a17d0d94ef74d8650dcba1961d182f964d56ef01016353d4aa21462f0e82ad6` |
| `sft-code-swe-rebench-openhands` | `u000.part0011.jsonl` | 300,151,592 | `bb64801bda149fcfede715a6dc5a9b3ee1a6bf49f49633548e440b1e751d446c` |
| `sft-code-swe-rebench-openhands` | `u000.part0012.jsonl` | 300,287,427 | `2694507e78ed0fe68e86e0092e56b5575c0339ba542d5346a8b1a5fb0ddb52ec` |
| `sft-code-swe-rebench-openhands` | `u000.part0013.jsonl` | 300,184,759 | `2f80ff7d32a33e4fcecac5fe2144944b30f16586567f176d2202e0bb40df8a39` |
| `sft-code-swe-rebench-openhands` | `u000.part0014.jsonl` | 300,011,047 | `fb7a2ced96f559341f6fec5599aaeaecf26535e310bfbb88cdd323a22c4af4f9` |
| `sft-code-swe-rebench-openhands` | `u000.part0015.jsonl` | 300,078,039 | `ec183e05281675e3aa1478fb1d8e93c5f2c9d77272fa9594340f9ba11f060edc` |
| `sft-code-swe-rebench-openhands` | `u000.part0016.jsonl` | 300,256,726 | `57ce9d49d74c28f569dd2ee8f3afec757ac7331934f749edf5e3e6dd63c7415c` |
| `sft-code-swe-rebench-openhands` | `u000.part0017.jsonl` | 300,214,227 | `f516d5b7da9f8c69cccd33b98d1529b9b2c52d1cf0374ce5218f35daefbb7610` |
| `sft-code-swe-rebench-openhands` | `u000.part0018.jsonl` | 300,022,891 | `3e2cc5e3862678d0f4697697d63a72064550675550bf23eda8e3fe61ad9c60a1` |
| `sft-code-swe-rebench-openhands` | `u000.part0019.jsonl` | 300,002,353 | `f48e61aae541b90af1583e7dafd0be4134560393e0683df423f949aaa4fd3192` |
| `sft-code-swe-rebench-openhands` | `u000.part0020.jsonl` | 300,151,854 | `969c07ff9c0292d167f973228de97cfd74e9dd5ad2539f0453f2b6aa2dc6ec5a` |
| `sft-code-swe-rebench-openhands` | `u000.part0021.jsonl` | 123,931,988 | `babd64b96ee76aff20f75a23912dd2e387b47abf381c9f630799c04e84b613b9` |
| `sft-code-swe-zero-openhands` | `u045.part0000.jsonl` | 300,150,459 | `e20dbc865f0a95f190d2685f11da97003b8a7e640d80e92ca3bda5660df7a99f` |
| `sft-code-swe-zero-openhands` | `u048.part0000.jsonl` | 300,102,355 | `2534532e52507f5aa7a65acaf950edd6aa4064064dd5fe5bc236497b1d1066cc` |
| `sft-code-swe-zero-openhands` | `u051.part0000.jsonl` | 300,046,774 | `d5d85e49d50a46e94499bdb09b70af404d009dda1a8593fbb30e5bef4ac8ddc5` |
| `sft-code-swe-zero-openhands` | `u047.part0000.jsonl` | 300,062,026 | `b55f7d45b72a878e05471c176f4d2591a480d40f521365a1fd62595775c0f66a` |
| `sft-code-swe-zero-openhands` | `u045.part0001.jsonl` | 300,064,551 | `bbab6721312cc6a418018adec516b837f8cf25028c336052595d14a3dae1a59c` |
| `sft-code-swe-zero-openhands` | `u048.part0001.jsonl` | 300,093,022 | `9112369a8a00036b4ccdee43a81e492ce407fb650862a2db2408478566755e69` |
| `sft-code-swe-zero-openhands` | `u045.part0002.jsonl` | 33,953,867 | `86b2e59de5d2bf86484155cf84337d907a95a0af3b465c53f0aa8612a684ca3f` |
| `sft-code-swe-zero-openhands` | `u048.part0002.jsonl` | 42,519,796 | `d954c774c450913e28a0acc4fcd4df5950be13f5cacd1017e0f1bc16a9ae5278` |
| `sft-code-swe-zero-openhands` | `u051.part0001.jsonl` | 300,187,625 | `ed98415246eb34b0b07116a31da90ceb6f8c5d86db173e0376c8d1ffb13d0732` |
| `sft-code-swe-zero-openhands` | `u051.part0002.jsonl` | 69,558,826 | `82344cd4a39bb4fdcedeb7a61ba7bf2a7ab26627d83bcacb3ee3555b77cb225e` |
| `sft-code-swe-zero-openhands` | `u047.part0001.jsonl` | 300,012,148 | `8f936712e160047d28bba82e65e138a68dd81863ccfbaa5274b2ebd522457669` |
| `sft-code-swe-zero-openhands` | `u047.part0002.jsonl` | 44,542,409 | `2ef9cd732aef67d1643124f49766b4151b4ea0d774b3ee05330027327695eaa2` |
| `sft-code-swe-zero-openhands` | `u050.part0000.jsonl` | 300,031,838 | `8d93bd9845d160bea21655cbe94c9ecfd6eda52f0d86b71f1764f83673f6b55b` |
| `sft-code-swe-zero-openhands` | `u052.part0000.jsonl` | 300,070,599 | `6fa64495246412f5a5677564b83f3b10f190c866fa846b71c54da5b2f711dc91` |
| `sft-code-swe-zero-openhands` | `u050.part0001.jsonl` | 300,028,446 | `8277a9777c70447473191b901659bd26ac5c2b9704babdbade4f34f3eb5e8160` |
| `sft-code-swe-zero-openhands` | `u052.part0001.jsonl` | 300,060,199 | `de9d10da6602b5d982a6516813b5e88ec598429c7eae1d8ccd93fc925ce043a5` |
| `sft-code-swe-zero-openhands` | `u050.part0002.jsonl` | 51,266,730 | `8834385b15efe898fa639aa17be7549f8efc24c465789e9dfa2fb3482ebc0f6e` |
| `sft-code-swe-zero-openhands` | `u052.part0002.jsonl` | 85,293,272 | `f747c12f03f01590baf570dc4263b9405f1892d377fe29e1f520e5411b0f98c7` |
| `sft-code-swe-zero-openhands` | `u046.part0000.jsonl` | 300,036,714 | `14ddf398b883e7464ec36990750fb282633d609b8ff5c53e5fe1f3534932b4b7` |
| `sft-code-swe-zero-openhands` | `u049.part0000.jsonl` | 300,098,211 | `56c99f562de0ce23d390ea022896d3b37cf9750db660658b1458902aaaf692b5` |
| `sft-code-swe-zero-openhands` | `u046.part0001.jsonl` | 300,045,659 | `625e9589fcecc422527256399f8b66d81ffd7cbb3109b01c1acde4e66071af65` |
| `sft-code-swe-zero-openhands` | `u046.part0002.jsonl` | 39,013,935 | `5dfe5d0aa8a3a6e9805d772e97794eac7e60717a9f18a92554f4acdaf25cd741` |
| `sft-code-swe-zero-openhands` | `u049.part0001.jsonl` | 300,065,991 | `28565ca48f1882d9da5a9be58c580700acf7bddbb17be4b162cb6787064b4401` |
| `sft-code-swe-zero-openhands` | `u049.part0002.jsonl` | 39,225,032 | `b9cbb5ec2f28cf75e01f6b981b28fb0031e673fe39ad40eb1b835d756a155c4a` |
| `sft-code-swe-zero-openhands` | `u044.part0000.jsonl` | 300,070,849 | `88c52568118aa89c90927964ae3824f42d8e4b047cfc2391ddb44246c71b393c` |
| `sft-code-swe-zero-openhands` | `u044.part0001.jsonl` | 300,030,212 | `0940ffab0590553bbd37880c39aee920e32df03d4ad0e04592fb8f7253bbaa02` |
| `sft-code-swe-zero-openhands` | `u044.part0002.jsonl` | 33,356,579 | `6165d89469c9c5130fb30b4822ac6f0fea93749dd2f172ec684dd5a50e2ec8f4` |
| `sft-code-swe-zero-openhands` | `u042.part0000.jsonl` | 300,083,291 | `ecf5b3b97abfd4143b06c574b32091dd07ab7cc0bea577ec68652509e67bcb4e` |
| `sft-code-swe-zero-openhands` | `u042.part0001.jsonl` | 286,098,097 | `0fc9d5d014bca0a15950d75000ac0f3afed8d7eaacc5bfab49742e7818c0bc6c` |
| `sft-code-swe-zero-openhands` | `u038.part0000.jsonl` | 300,008,731 | `7ae974e1ce31de65201f6842af357b9d9fef52264712bb15f41b31c575f39260` |
| `sft-code-swe-zero-openhands` | `u038.part0001.jsonl` | 259,797,047 | `643257f749e2122b7c6b8a67bf898e1b0fdec3ddac6e9b2e110b4ec58ce41a08` |
| `sft-code-swe-zero-openhands` | `u043.part0000.jsonl` | 300,047,467 | `67e798c632faaddfa2b7d0296c7ec2a93acc08bae5534a38e44df5bcb75d0a99` |
| `sft-code-swe-zero-openhands` | `u062.part0000.jsonl` | 300,046,264 | `63124fbb0cabda12b51f5672afcaa386e8a57a674c049aa49a9fdf6c03856f7a` |
| `sft-code-swe-zero-openhands` | `u043.part0001.jsonl` | 289,582,629 | `30a2ac1b8744f753007f86f179ce648ad73cce8902dd00dbc504120a64229770` |
| `sft-code-swe-zero-openhands` | `u062.part0001.jsonl` | 279,906,783 | `c04483a3b1751de61279bc61fc7ccf7c075f6ecdedbf9327d13396ab8987e9bd` |
| `sft-code-swe-zero-openhands` | `u040.part0000.jsonl` | 300,076,641 | `ec0818dfd860a2849a411af0f0932d7747be929605ff4912862c0079fa55617b` |
| `sft-code-swe-zero-openhands` | `u040.part0001.jsonl` | 282,642,225 | `a666ed04e6c39d8fe5c9ef8c2c7a1616063e0fc7e4ddfdcdba326616c392b2e2` |
| `sft-code-swe-zero-openhands` | `u041.part0000.jsonl` | 300,026,269 | `254bf1c0eb8466b83cceaff4a765642e2b0a672063f514ba67b9faafb1d2e09a` |
| `sft-code-swe-zero-openhands` | `u041.part0001.jsonl` | 281,984,411 | `514938e4258daa683111188ddd405dc03697495a04d606d5337ca7302068e735` |
| `sft-code-swe-zero-openhands` | `u034.part0000.jsonl` | 300,009,326 | `a4288f4df16b9675266d277b578698aa88a2f5d618c9d4286c93d74f97172115` |
| `sft-code-swe-zero-openhands` | `u036.part0000.jsonl` | 300,133,482 | `8663c9b2ea0bbb3a9ac855d7422f2bd6c3be5e3301880a87d7690e35176dd0f0` |
| `sft-code-swe-zero-openhands` | `u034.part0001.jsonl` | 260,627,151 | `60e3ef0159541fc834e33254dce581864b0408b581939303f7793ef586a36757` |
| `sft-code-swe-zero-openhands` | `u036.part0001.jsonl` | 262,812,942 | `082641367ebf53fb7a5a67b4775a2007c3d024f9518719b21401e8252b632d35` |
| `sft-code-swe-zero-openhands` | `u039.part0000.jsonl` | 300,032,802 | `25240467a96e107ee6d3cc7645a83f685a63665a1c124f24ad7275dde3f1e4c2` |
| `sft-code-swe-zero-openhands` | `u039.part0001.jsonl` | 260,517,829 | `7162b055f8bfdfd3d84faf308d4d655aeaa9de2b9d6f84cebaef7c0121675518` |
| `sft-code-swe-zero-openhands` | `u035.part0000.jsonl` | 300,125,560 | `ca13a54578618afe79f63541e45cfa3e682162a5e3d9afc5d3165fb9c767628d` |
| `sft-code-swe-zero-openhands` | `u037.part0000.jsonl` | 300,077,761 | `70eacc86e9ab7c20506194c19e78e36353c33ae3921f2f4972ae21c6a6a63218` |
| `sft-code-swe-zero-openhands` | `u035.part0001.jsonl` | 257,066,891 | `16181310dbee33773a12ea8fc6cde0d78d1ffff7e604156b8d26baaaa8787ba2` |
| `sft-code-swe-zero-openhands` | `u037.part0001.jsonl` | 257,730,683 | `deb648799c828950abb14f39467133c964a6efc60f382bf6d1c07ef6c6aa893c` |
| `sft-code-swe-zero-openhands` | `u009.part0000.jsonl` | 300,066,146 | `1c7d46a85b55d2b0c09f8ac9a29c38a35a44f750e48b0bec7b699f7dc629aaa1` |
| `sft-code-swe-zero-openhands` | `u009.part0001.jsonl` | 224,294,229 | `266d3737ed67c97c38ee0a828e50812d0a47d3a5b82c8262f577f18b8e8f16a0` |
| `sft-code-swe-zero-openhands` | `u030.part0000.jsonl` | 300,029,063 | `65c2ffcfb61d3471afae3e25ce4fb35944323bee1893e087ac4a898465e9fa48` |
| `sft-code-swe-zero-openhands` | `u030.part0001.jsonl` | 222,774,007 | `91fcb9775f517e9e752de92469ec3efefb99bf8e5912c299c686722f33968038` |
| `sft-code-swe-zero-openhands` | `u061.part0000.jsonl` | 300,048,324 | `eebd20dcd1efe9529884722ac45c4b4b42ed84508c331b00f97721536e2c27bb` |
| `sft-code-swe-zero-openhands` | `u061.part0001.jsonl` | 253,774,686 | `0fb34e3a35665e74fa3499e624159dde58c69df5b32c1f24749dc63c6455de02` |
| `sft-code-swe-zero-openhands` | `u056.part0000.jsonl` | 300,019,982 | `7dc31d9f326b6cefd630de74443dc3918916f273947a9ebc28e4b20f1fd65451` |
| `sft-code-swe-zero-openhands` | `u053.part0000.jsonl` | 300,028,076 | `fd0b633feb056010bbc47aee9b5590513208b6b170ca504ed70861e6c8830308` |
| `sft-code-swe-zero-openhands` | `u056.part0001.jsonl` | 223,328,777 | `7de8cb796405730419462e5be9c17f759bd643e728f7fa154176907f143b0d73` |
| `sft-code-swe-zero-openhands` | `u053.part0001.jsonl` | 240,281,446 | `381051e4f76e5a48ceca2efcf4a5f2adf40ef7ac6c4d6e8b4e3b2827c0d7e207` |
| `sft-code-swe-zero-openhands` | `u004.part0000.jsonl` | 300,088,855 | `c1de12e994023c65f6341508ad946834b323e0fed19174d526d6e6ddc1aa3cc2` |
| `sft-code-swe-zero-openhands` | `u004.part0001.jsonl` | 221,696,750 | `2402317045e1550e9d849a934703e028b07a772933e8dbd4cc21266c5ffbabe7` |
| `sft-code-swe-zero-openhands` | `u033.part0000.jsonl` | 300,048,958 | `a5360c788125ad35535138b3c99fac127777b710bc541404b7725dcde5369c8b` |
| `sft-code-swe-zero-openhands` | `u033.part0001.jsonl` | 234,847,100 | `6f91c1bcb0edaa0a98e3ab29a7c3d174e8d2533ff4da853f503e433984e53369` |
| `sft-code-swe-zero-openhands` | `u020.part0000.jsonl` | 300,164,785 | `75f676ec9a86c9d30af58bde0a41b4681397fb246f4c9f713e3c7340bf2451ab` |
| `sft-code-swe-zero-openhands` | `u020.part0001.jsonl` | 222,679,158 | `6e281f93c49dcc77f4ec069756e89de380c2f9898e372ca4364e8ce78d8e74ec` |
| `sft-code-swe-zero-openhands` | `u021.part0000.jsonl` | 300,017,275 | `8aa78719cbcfba78f1de18151e11ac928e725ec01faad711099a4d33b774e05d` |
| `sft-code-swe-zero-openhands` | `u021.part0001.jsonl` | 229,820,829 | `aa58e78b3b7facb2e2d8efb0aeb4f7b19403d4de77562b532876a6d94a2fc3ad` |
| `sft-code-swe-zero-openhands` | `u010.part0000.jsonl` | 300,069,688 | `575408f4fc5cfcb6443735d75cebf8f2e559e8a7df8b8e6d92e7d71587c3468b` |
| `sft-code-swe-zero-openhands` | `u010.part0001.jsonl` | 231,565,016 | `590e64d00efb6aa53a91ae8067ca14be03a1ef044f050c57b7af2fa930032de5` |
| `sft-code-swe-zero-openhands` | `u027.part0000.jsonl` | 300,057,116 | `04d05981b6081febc6b42742687d42f8360ae4fae4bc88136823b44627f701d2` |
| `sft-code-swe-zero-openhands` | `u027.part0001.jsonl` | 227,834,940 | `7feb155ade02d8138b76fffc762adea850101b232c10e14513700e0ebea0a80a` |
| `sft-code-swe-zero-openhands` | `u029.part0000.jsonl` | 300,076,665 | `8b41ba5951de48004b3e843d0db794dc41a04e9595cfff269df530a54852b57f` |
| `sft-code-swe-zero-openhands` | `u029.part0001.jsonl` | 226,863,475 | `e7bb715f77c9274203b643c61722ac8e4747a691f6ea8ad00589cb77b882dc0f` |
| `sft-code-swe-zero-openhands` | `u026.part0000.jsonl` | 300,006,474 | `8d429869ef771fdb0b959054146fe9b5c7f4c53aecc5f0ed6ff1b7225859cee5` |
| `sft-code-swe-zero-openhands` | `u026.part0001.jsonl` | 228,609,540 | `c81947dbe93e47ece4df581d6d84fd7276d2cf1b9c578a2cea49b8a70e2b1167` |
| `sft-code-swe-zero-openhands` | `u008.part0000.jsonl` | 300,073,998 | `087ae8784842e2347266a804645515c8832e9ca3f21632080d96ad099f02ab1b` |
| `sft-code-swe-zero-openhands` | `u008.part0001.jsonl` | 224,869,646 | `2fe31909c33b175b9c48f3dd00a6c128ebaa097dafa4449a6318825e3dbdcc6d` |
| `sft-code-swe-zero-openhands` | `u013.part0000.jsonl` | 300,105,476 | `23da618bf439cea613c972090752552ca9c89da167bbabc1273c8126b90ee96a` |
| `sft-code-swe-zero-openhands` | `u013.part0001.jsonl` | 220,410,838 | `d2454a9f88bca430dc5a770951004fc4386d27bf53e52ed70bf6a74e602638dc` |
| `sft-code-swe-zero-openhands` | `u031.part0000.jsonl` | 300,011,295 | `f91c4a301a1fa951277adffdb90b2fb17de6505fe04a5aeae8fff42a9440c54f` |
| `sft-code-swe-zero-openhands` | `u005.part0000.jsonl` | 300,013,363 | `8c1fe3ea5ff024c0effeeea06ddee9f2ab74237fb33ab38131ad09697711ca0c` |
| `sft-code-swe-zero-openhands` | `u022.part0000.jsonl` | 300,054,557 | `ad8090a8637dce201308282c38cea49d9cdbf335e58067e1583ff10cce7ef49e` |
| `sft-code-swe-zero-openhands` | `u031.part0001.jsonl` | 226,669,051 | `4a35f89b93ac92b6a9490c89b52d5f05b29324ac1a13f8fb4c27884a78a03c2a` |
| `sft-code-swe-zero-openhands` | `u005.part0001.jsonl` | 220,751,569 | `2020515e0d62a60edc7dd07e63536750e767096b96812d477a29a72d50d7aa57` |
| `sft-code-swe-zero-openhands` | `u022.part0001.jsonl` | 227,524,515 | `7b6d5a13266e272a28a6be9cdaf9360679b71075c31d3dc29a4c52c2c369e9b9` |
| `sft-code-swe-zero-openhands` | `u006.part0000.jsonl` | 300,010,750 | `a5956a34790302b58b2c9bfb933a2e57f27d32f4e4f79b37e13388035c41d852` |
| `sft-code-swe-zero-openhands` | `u018.part0000.jsonl` | 300,059,288 | `0ea96826256446fc3be9b85ea175ea10fbc22bcab59ff0eeb637c19edb33eeec` |
| `sft-code-swe-zero-openhands` | `u006.part0001.jsonl` | 222,434,990 | `25b5881ee92b91510ae1422247a1991dcf8915ba6c1a390b6e624248a16b88b0` |
| `sft-code-swe-zero-openhands` | `u018.part0001.jsonl` | 227,070,136 | `c53e59610664f7f56fb86419d29e21143ebcc89f28ec0a1474ae691e3a57d439` |
| `sft-code-swe-zero-openhands` | `u015.part0000.jsonl` | 300,008,517 | `c433a5a65a40f4f5a7e90e4afe446dbadb8da110a212f92073e65eb4c0ad16b9` |
| `sft-code-swe-zero-openhands` | `u015.part0001.jsonl` | 224,836,399 | `44ac19aa9d81e2ea19f9663a105e978b6b14f65b22614ce6ba63bf1213b4b941` |
| `sft-code-swe-zero-openhands` | `u011.part0000.jsonl` | 300,071,835 | `a957645304fe115b2adbb149a3432d63a08be08a0510ec0441912f94f81a2017` |
| `sft-code-swe-zero-openhands` | `u023.part0000.jsonl` | 300,068,149 | `17b3042c40b1d3276d1272f7fcac9035f6332335921b641c7385b8318c22c0a0` |
| `sft-code-swe-zero-openhands` | `u011.part0001.jsonl` | 225,868,505 | `6295fb3c9dbf092ccd477e7759c7816cc5c8c93f7c3b45c3b661bd801345daec` |
| `sft-code-swe-zero-openhands` | `u023.part0001.jsonl` | 225,977,033 | `227893d4cddc91a5c8d21584061769bbafdbf87f181e2d93fd02a3e8c1efe629` |
| `sft-code-swe-zero-openhands` | `u012.part0000.jsonl` | 300,073,583 | `5798d80f7ff0bda017e5ac8828f72fd35b1c4e1d578789456e18a5f937707f5e` |
| `sft-code-swe-zero-openhands` | `u012.part0001.jsonl` | 226,245,624 | `170220ec08eb364aab8328fa3fc76a2afd66e1b9a6c34977c91205ef4725625f` |
| `sft-code-swe-zero-openhands` | `u007.part0000.jsonl` | 300,063,282 | `434b8adba99d021fc8753c0d5af43557145362056bb0d864e06cffc66979df9a` |
| `sft-code-swe-zero-openhands` | `u007.part0001.jsonl` | 223,863,771 | `baafb983f403126508fdb75f29aa1f151b44a9d49cc251f85486f1e4a8660ad5` |
| `sft-code-swe-zero-openhands` | `u060.part0000.jsonl` | 300,018,335 | `4d1d4d6c4d22020dcb761da1c4d74b84d7f85e2dd5dcb6c2309b21c8cbf962f2` |
| `sft-code-swe-zero-openhands` | `u060.part0001.jsonl` | 230,560,447 | `19521a0d4eff06981da97c348c7d64838da8639dd9dcc8718fe23ea727e5e10a` |
| `sft-code-swe-zero-openhands` | `u016.part0000.jsonl` | 300,046,918 | `5e01f5825e377497c78e8e760a18a2a24224f71e4ab7aef8b8c16bec37e67387` |
| `sft-code-swe-zero-openhands` | `u016.part0001.jsonl` | 226,273,462 | `247a21c7427d8ace87f9e60a2638a9e02731e1674b1d2c7dc67f6d19feb85411` |
| `sft-code-swe-zero-openhands` | `u032.part0000.jsonl` | 300,023,069 | `53ba9272beb4b141179d2870cf8004fcd1e0f293039708fd2a46339db6f88f58` |
| `sft-code-swe-zero-openhands` | `u032.part0001.jsonl` | 225,776,990 | `435b49328e2ba8ef27f1fe910124a00359c62e1ea9daa4d9c6fb21d8fdb3ef0c` |
| `sft-code-swe-zero-openhands` | `u014.part0000.jsonl` | 300,078,435 | `b65c69d707a8f0e614bf093062157be8b4887ef1d1cf44ed5a086d178ecd53ca` |
| `sft-code-swe-zero-openhands` | `u017.part0000.jsonl` | 300,019,222 | `506a37dcb0820801a65e4e52e4cd7ba08b4ab9a192ca3549e48a37290537a1b5` |
| `sft-code-swe-zero-openhands` | `u014.part0001.jsonl` | 221,784,267 | `58a755240f84613a254a81f50715003fb4cbd0bbef3254dddbdc9e1763356cbe` |
| `sft-code-swe-zero-openhands` | `u017.part0001.jsonl` | 226,423,996 | `bb9d508596444b69e597a9110b2f12cd82ba3cd550e3ce2637cc10f3d0c7d441` |
| `sft-code-swe-zero-openhands` | `u019.part0000.jsonl` | 300,005,022 | `0f7c4da158f03a8c6b23df55204c9c0220800bd1ad796f2d0bb2eeb234da375c` |
| `sft-code-swe-zero-openhands` | `u019.part0001.jsonl` | 226,791,728 | `ea92874bf2069340e95ae8450fd10df3568a80d7ca03f3b0b482105bfc8d9f51` |
| `sft-code-swe-zero-openhands` | `u028.part0000.jsonl` | 300,002,525 | `1a8149030c344a7648d0f9b607a665a8769487b28d000088d176844864a13b47` |
| `sft-code-swe-zero-openhands` | `u028.part0001.jsonl` | 225,163,584 | `5ba710504dcc409269f04394692fcd1ec39be1c9ec006fa2e1be6806807ad9c6` |
| `sft-code-swe-zero-openhands` | `u000.part0000.jsonl` | 300,018,833 | `d78945f5261ee6eeea19e67fb989762ab33fe41afa64409a87bf2cb104fbc041` |
| `sft-code-swe-zero-openhands` | `u025.part0000.jsonl` | 300,001,902 | `84123057af48ece34465ee6489bc50806cb18aae53eca4b33e3d319895821c24` |
| `sft-code-swe-zero-openhands` | `u000.part0001.jsonl` | 227,698,379 | `4e2f1a939334d8b4c77572ec74778100fa75fe3f7566113a712017b94c7ccc18` |
| `sft-code-swe-zero-openhands` | `u025.part0001.jsonl` | 222,277,854 | `e81194a92452e73c1a8a00c8975f8a75fdd40d8bbddc0ef36e4b0e41276e903a` |
| `sft-code-swe-zero-openhands` | `u003.part0000.jsonl` | 300,100,975 | `fdacebb6ad09dc168c591fcd0143abb685bc5c7d1aa1079c59b4f15cface472b` |
| `sft-code-swe-zero-openhands` | `u003.part0001.jsonl` | 221,549,781 | `e8774c961a4813351a86be80792a5a6b378addd3cb8ec0026bc4b1c52b317a79` |
| `sft-code-swe-zero-openhands` | `u057.part0000.jsonl` | 300,044,451 | `dac6fb4f3f0391f653265b748fddc4db78b1845aab771775a4db0085143f3233` |
| `sft-code-swe-zero-openhands` | `u024.part0000.jsonl` | 300,018,247 | `0e9501726e9ee381807767c1696bd2d3a6aa1d8da3ff33ccc105d11dbd47dbde` |
| `sft-code-swe-zero-openhands` | `u057.part0001.jsonl` | 222,114,052 | `25921cfa4c1eaab4c67d1aab41e8dbb547887f6c37a7b836963d2a698595e7f9` |
| `sft-code-swe-zero-openhands` | `u024.part0001.jsonl` | 220,519,172 | `e1f0ef4926d43857247aa7a2f1de42a624424ddba03b821bf6bf2a9df34b2236` |
| `sft-code-swe-zero-openhands` | `u001.part0000.jsonl` | 300,024,578 | `3e7ca3ffa1961a85f0436d21935e87f1ce5a63a1f93e231c87722e53e26648f8` |
| `sft-code-swe-zero-openhands` | `u001.part0001.jsonl` | 221,003,182 | `c31884117bbc2e5c267a77d1bf47297e647eca62bd916ddba02fdd41cf49cb90` |
| `sft-code-swe-zero-openhands` | `u055.part0000.jsonl` | 300,083,566 | `3ea0df95edc8911c280c213b44d6828b1a32b3d0a691ab4305c744fabfe5220f` |
| `sft-code-swe-zero-openhands` | `u058.part0000.jsonl` | 300,148,751 | `eb3b49ba29e0d582c031a253ff27d17e0f497b5fd64896fbaa77f35642a427ae` |
| `sft-code-swe-zero-openhands` | `u055.part0001.jsonl` | 218,822,572 | `d076f9c6701e728d8db3482ad42970ca0be45b96be859f28ad3e6403ec8417cb` |
| `sft-code-swe-zero-openhands` | `u058.part0001.jsonl` | 217,820,697 | `5ade8f6e168b66d8fb8fa6f3832f00c18cd5b0dd4ee5350c6d954b86a7d3d1c3` |
| `sft-code-swe-zero-openhands` | `u002.part0000.jsonl` | 300,121,822 | `48d76908ec5618844746cea891a472ce6bfab938bae49ca68179dc8bc33d56ac` |
| `sft-code-swe-zero-openhands` | `u002.part0001.jsonl` | 222,031,374 | `c0c68bf884c657c40011af29d4676f0692612977651c27a629a44dee92158f9b` |
| `sft-code-swe-zero-openhands` | `u054.part0000.jsonl` | 300,004,593 | `3dc068f199e67c64a7fe918500635f6acd7d2b7b42084b030d86ba430c495ed7` |
| `sft-code-swe-zero-openhands` | `u059.part0000.jsonl` | 300,111,704 | `e86cb016205fce6d795e1743e973edf146ddffc82c136b2777af0ca635da5a7a` |
| `sft-code-swe-zero-openhands` | `u054.part0001.jsonl` | 188,035,216 | `f0983439254caa512b0d286ae1c40b80e8eb0667a6429cb617a372ffecd4c084` |
| `sft-code-swe-zero-openhands` | `u059.part0001.jsonl` | 216,980,839 | `87b4e264cf828fbfecd399653eadaaa00390227dd54d30280dddd3ad135567f2` |
| `sft-code-swe-zero-openhands` | `u063.part0000.jsonl` | 300,051,959 | `5a99bbdddd88defd6cf65ce0ac1057c51d462e23262b3fc6c723ee9605b28295` |
| `sft-code-swe-zero-openhands` | `u063.part0001.jsonl` | 76,003,515 | `b689aa93304adec95025061c3ac80b14d86477826f40129e489d31428165222f` |
| `sft-indic-aya-collection` | `u000.part0000.jsonl` | 18,295,624 | `ef24b5e2b63a8a575fbc740e59d19e841e8beefdcb167db2547ca90c4826ee50` |
| `sft-indic-aya-collection` | `u001.part0000.jsonl` | 14,855,976 | `308703c234396aadd1b3d898e47be278a2007f462e5863c2d2d0d9acc46df92b` |
| `sft-indic-aya-collection` | `u006.part0000.jsonl` | 9,367,228 | `4f6cc3aef5552625aad21099ea1c59047f9cf7d79d9fb1616f13523fb2729d37` |
| `sft-indic-aya-collection` | `u002.part0000.jsonl` | 8,563,170 | `c4bc9266201b9c324b1dc999c9646f000b492586bf45c926843d6e30ba25c26e` |
| `sft-indic-aya-collection` | `u003.part0000.jsonl` | 1,207,315 | `0a38c53bd133a4258938c424c4f8678d3ed89cf3c6e6e641039c34b0a3460ec8` |
| `sft-indic-aya-collection` | `u004.part0000.jsonl` | 1,165,269 | `de8057d501c735071ee129e6355d6d5fdeef187a7fb82c35766a79a5eb591f22` |
| `sft-indic-aya-collection` | `u005.part0000.jsonl` | 300,004,546 | `5a064175aaaa96501a966b53a1836a5265e2315b4c94f77f202a396e9f4569e1` |
| `sft-indic-aya-collection` | `u007.part0000.jsonl` | 527,578 | `19b606be3428d6b6eb5558011de95c0b66124c77721ffd882aee24d4c7860ff8` |
| `sft-indic-aya-collection` | `u005.part0001.jsonl` | 300,001,467 | `0371f22f9d22163cb8ecafcef848df762d1dd2f035e63a4f44913db7639f1452` |
| `sft-indic-aya-collection` | `u005.part0002.jsonl` | 300,002,893 | `9e24f61c41c84bc4d2a8da3fe891aee3529c887e5d894a815806a23223ea04e3` |
| `sft-indic-aya-collection` | `u005.part0003.jsonl` | 300,001,216 | `fcaf62c3b1033ff96c4688a3ade68572076502f65961db56947543d1970cee31` |
| `sft-indic-aya-collection` | `u005.part0004.jsonl` | 47,264,667 | `7e2baf1ce60f0bff257a1986864c0303921d3a3b66bad905d88b847697e26d8f` |
| `sft-indic-aya-dataset` | `u000.part0000.jsonl` | 106,423,427 | `fbaf54e2913face83c7a9d1a25b87e086ce574b5debb840d2d159681b0bcb2ea` |
| `sft-indic-indic-align-dolly-t` | `u000.part0000.jsonl` | 16,609,790 | `3af21a7c294ccaa362cda5b22af00b538879f5683dc5745a7aedc26efe437786` |
| `sft-indic-indic-align-oasst-t` | `u000.part0000.jsonl` | 88,323,173 | `d672b433316d3fba14398ded7bf6c4583002669ec0cf15b8262165b6d0ef3480` |
| `sft-math-nemotron-math-v2` | `u000.part0000.jsonl` | 300,037,768 | `ebac11cbcbe6d89b871c633bceabaf5ac72f64686aa093b4c35e64de21b5a4ce` |
| `sft-math-nemotron-math-v2` | `u000.part0001.jsonl` | 300,085,349 | `552bd093abc2ff9f4e575f1c871a5f12ba049ec3c505ecc847c5a3f3b516d057` |
| `sft-math-nemotron-math-v2` | `u000.part0002.jsonl` | 300,009,147 | `c8a509051754d1ef9e3793268a55a419d743ba0859de063bbf53abea5175a3df` |
| `sft-math-nemotron-math-v2` | `u000.part0003.jsonl` | 300,003,989 | `2d36e011fb462cb75ca3df309de96159fc46b7201fe718af619512aa147005ba` |
| `sft-math-nemotron-math-v2` | `u000.part0004.jsonl` | 300,105,552 | `919733725abe1acb8a0249464fd9b56121a89e613f41a63351d8a33c20b5d480` |
| `sft-math-nemotron-math-v2` | `u000.part0005.jsonl` | 300,101,200 | `1a791db3547248139fb96c710d525e495548b39dbf3f5600cb2650f2c2ed0a90` |
| `sft-math-nemotron-math-v2` | `u002.part0000.jsonl` | 300,026,748 | `cd929f5022ada43ec9d8b2a22a46b75b11b810df4486aff361030f6a7e47a229` |
| `sft-math-nemotron-math-v2` | `u000.part0006.jsonl` | 300,079,112 | `de76599b6d323ac760315b30ee79bf12d7dd0dcd48dbcd63ea2568120507d3a5` |
| `sft-math-nemotron-math-v2` | `u002.part0001.jsonl` | 300,117,121 | `b70121e96ffa6c422cc82b51ec71db54d93d810d163e301fff08712ccac6048e` |
| `sft-math-nemotron-math-v2` | `u000.part0007.jsonl` | 300,046,424 | `5974212c0e7dc7ae3fe0eb0555a3de954b7478fbe8768df63c6a0f90a5be8436` |
| `sft-math-nemotron-math-v2` | `u002.part0002.jsonl` | 300,048,183 | `92403ad1da088981ea534904fadbabfae7eff9901cfce836a23a6bb04f67f561` |
| `sft-math-nemotron-math-v2` | `u000.part0008.jsonl` | 300,072,766 | `dc96d0ee7d87e82a249a5ad80f12a319a0d406a6a324fb3937fb6bf9c5ce30f9` |
| `sft-math-nemotron-math-v2` | `u002.part0003.jsonl` | 300,002,468 | `6db7f77c727d89e3f99f1306409d9f55f048174ca80c66c2343b78473de55978` |
| `sft-math-nemotron-math-v2` | `u000.part0009.jsonl` | 300,058,129 | `120d5a75a6c7b06ad520b8eb4bfd299e16a574edaa616196ad8ef2747da4c305` |
| `sft-math-nemotron-math-v2` | `u002.part0004.jsonl` | 300,013,738 | `5270c306eee2544957341aa711bac2a9944be0a9e328b21f8fc9978128b312c1` |
| `sft-math-nemotron-math-v2` | `u000.part0010.jsonl` | 300,125,611 | `7a59232b28291fb5fad4e1d8e9d698c2a26ce42f6983c58612d8b65befbf80e7` |
| `sft-math-nemotron-math-v2` | `u002.part0005.jsonl` | 300,008,636 | `7763183801e20462dc97804b9a3de787de6d7888fb4bab5f4bf503e2243113b7` |
| `sft-math-nemotron-math-v2` | `u001.part0000.jsonl` | 300,042,295 | `b6394fb96b490b7ba5b7855f97ee380b6c8ca47ede975e6b9193859b29072ed8` |
| `sft-math-nemotron-math-v2` | `u000.part0011.jsonl` | 300,125,510 | `56ece8689e2c6603a3762fd954d66bced7b7f6d06d702585b6f8eaff97b4fa15` |
| `sft-math-nemotron-math-v2` | `u002.part0006.jsonl` | 300,036,570 | `7e59c7eb4b4d63fce676294aa7f69386c1885118a393f3f9c25062af47562183` |
| `sft-math-nemotron-math-v2` | `u001.part0001.jsonl` | 300,094,546 | `f955efcb2299a1bc344e66ce0fd09e678624a01a91f57ea3bda429693ca45623` |
| `sft-math-nemotron-math-v2` | `u000.part0012.jsonl` | 300,019,065 | `9545183d6308a493364fd074bccbed2b62321548339d8ba724cb424b415afa2a` |
| `sft-math-nemotron-math-v2` | `u003.part0000.jsonl` | 300,005,514 | `22a46eeb89a2a8d72191790cfbd20c17b463bf4291e8c9f4a0cec1e3b31acd1f` |
| `sft-math-nemotron-math-v2` | `u002.part0007.jsonl` | 300,130,498 | `60eb071288778b784ae705364eea8f8bad2ec4ffa89e3191aaeb76d57de9e0c2` |
| `sft-math-nemotron-math-v2` | `u001.part0002.jsonl` | 300,025,434 | `d73dfcbde96192233d9dad05aa444192ce8a66bca96c68fd6b5810e07ac9013a` |
| `sft-math-nemotron-math-v2` | `u003.part0001.jsonl` | 300,001,575 | `04021a7241786e902b8990028e0437d21be85b0185f729178ba2da09a28d2c52` |
| `sft-math-nemotron-math-v2` | `u002.part0008.jsonl` | 300,026,294 | `862eb6016d1ef6cd906fa9916555dd11d143a025b618158756bee00078351683` |
| `sft-math-nemotron-math-v2` | `u000.part0013.jsonl` | 300,005,868 | `75b6d4d2b4a241144a07bcacadfc486b319ada16a07bbfbfb8bfdb0de2d0f358` |
| `sft-math-nemotron-math-v2` | `u001.part0003.jsonl` | 300,106,482 | `4816bbee77c2a77f78584516042bec89bb4f33b566ae50c733b56fee0f9fce79` |
| `sft-math-nemotron-math-v2` | `u003.part0002.jsonl` | 300,002,517 | `04a22fc18181b9778f794288d4f8e151084530acc7634c050429870146ce0392` |
| `sft-math-nemotron-math-v2` | `u000.part0014.jsonl` | 300,019,614 | `03da752b0ed224acb8d142549422d4c6f26cc136ea05b80b7025a32b0e812ec4` |
| `sft-math-nemotron-math-v2` | `u002.part0009.jsonl` | 300,023,506 | `4337c0e2c5d5f09ff9f671893351aacfa5612e003cce191c43c9286727b168d8` |
| `sft-math-nemotron-math-v2` | `u001.part0004.jsonl` | 300,039,922 | `e14b5f43538875ac0dd22845f49cc87322d6a1ae34bac3d9ff7bfd80f53c6129` |
| `sft-math-nemotron-math-v2` | `u003.part0003.jsonl` | 300,002,082 | `3abaa486a3d1e2dd00a86b24a6eaf3972db3a2b950853d5fde6878cd25194205` |
| `sft-math-nemotron-math-v2` | `u000.part0015.jsonl` | 300,008,655 | `7afe6028d230396ec7115dc7538c510c15fc28924f053dc8b5cb6a82b061572a` |
| `sft-math-nemotron-math-v2` | `u002.part0010.jsonl` | 300,043,545 | `ce00144d8ad3e7d0e6586eae87be2cefa46463b8b28d9071c9adf067c9d9655f` |
| `sft-math-nemotron-math-v2` | `u001.part0005.jsonl` | 300,040,552 | `d6ec4dd09e4ceea3fadc7d4c48ca53c7eec0ee39acbee7e2eaeff421fd5a393f` |
| `sft-math-nemotron-math-v2` | `u000.part0016.jsonl` | 300,015,089 | `79157a7dd4aab32e4288d0450bc49905a2b7f886abb6807eb61b1d71d2bcb8a3` |
| `sft-math-nemotron-math-v2` | `u002.part0011.jsonl` | 300,007,582 | `1a9af05ea10965b486ecf6d3b5e6d2812c89255669d62b6c10527af42c90a7d9` |
| `sft-math-nemotron-math-v2` | `u004.part0000.jsonl` | 300,011,632 | `dc76b50a648933be117aeb4697f3049202e9a7cfea42003827ebd09eaa4f12eb` |
| `sft-math-nemotron-math-v2` | `u003.part0004.jsonl` | 300,003,644 | `2e99974cf97123d136e735fe966c0ccd1bc01a2ae40416c82a288d88b7ac6767` |
| `sft-math-nemotron-math-v2` | `u001.part0006.jsonl` | 300,104,830 | `86921c93c2811480b0efe949f37f35d60ded8b8893686966d2d1498f56683644` |
| `sft-math-nemotron-math-v2` | `u002.part0012.jsonl` | 300,040,037 | `6bddd58ca866bc6e4c16bdeaaf49fea675261272bc5707bf494b405adf289c35` |
| `sft-math-nemotron-math-v2` | `u004.part0001.jsonl` | 300,008,041 | `914bb642172af462bf7afaf1d4f01eeec0fcc03aeb6c03d1d78235ebeb845dbe` |
| `sft-math-nemotron-math-v2` | `u000.part0017.jsonl` | 300,033,230 | `55d3e661d9e3389f145d2569bdf1008f1f0fe3e6753d296cf0b8e7269b3b6472` |
| `sft-math-nemotron-math-v2` | `u003.part0005.jsonl` | 300,003,842 | `d8e74870dd7a3f023828c4527177f39dd15b92b94f8d28980827dc3ffcb4913f` |
| `sft-math-nemotron-math-v2` | `u001.part0007.jsonl` | 300,029,807 | `c6a21b4814d28964df1ad49a9726e4d6900895de921b4cda7984c95e7ea8b506` |
| `sft-math-nemotron-math-v2` | `u004.part0002.jsonl` | 300,000,080 | `a6214f67e51340214d5dafbcb325b67c90f9993ea5967c5e68d92328583df730` |
| `sft-math-nemotron-math-v2` | `u002.part0013.jsonl` | 300,043,366 | `43b9ac889f1a44cd45855a908a4c3b9b51520e08e8f2f01e1f29186eab1a32b4` |
| `sft-math-nemotron-math-v2` | `u000.part0018.jsonl` | 300,025,239 | `5180132dda2fe1b9ff3b9d2625c2449e70dca5d7b0da0906e7599b873129179c` |
| `sft-math-nemotron-math-v2` | `u003.part0006.jsonl` | 300,001,816 | `49f95b1a1c488833abc3ff21ee5e834308566cddb6d6a028f5e137069cc402b4` |
| `sft-math-nemotron-math-v2` | `u004.part0003.jsonl` | 300,029,669 | `44b1e09881ae904d98233bac1918a668322055bc603a725394443b78d816f96f` |
| `sft-math-nemotron-math-v2` | `u001.part0008.jsonl` | 300,077,796 | `dddc73f319c1cf168d07e08ac8276ec7ce7ba38e5b42c4f81cd357223981f7fe` |
| `sft-math-nemotron-math-v2` | `u000.part0019.jsonl` | 300,028,419 | `1e23a57702a147784d9b32dc3f9051b4e67056d3cecbea3a88de0f6fe8cb1522` |
| `sft-math-nemotron-math-v2` | `u002.part0014.jsonl` | 300,015,253 | `d203ffe88589cb5b3042936f695460c4c66ceade5f30251b41e4c6cd858170ff` |
| `sft-math-nemotron-math-v2` | `u004.part0004.jsonl` | 300,009,138 | `b375edba09acf13cea0e6eb7af821c2ec313089c08436d1038fa5b91fe254a78` |
| `sft-math-nemotron-math-v2` | `u002.part0015.jsonl` | 300,014,198 | `dd778508c20adee8d71986ff80ba19763da3a12169860e06a8b248c2662defad` |
| `sft-math-nemotron-math-v2` | `u003.part0007.jsonl` | 300,004,950 | `16ce20458420ea9b5a6a2f4550885fdf920623be64a0a1b0d8c4c296dcf8d3ba` |
| `sft-math-nemotron-math-v2` | `u000.part0020.jsonl` | 300,016,712 | `865629089d649f2599201a4297c76a56f0c29cf421188741cf7023e674799c4d` |
| `sft-math-nemotron-math-v2` | `u001.part0009.jsonl` | 300,015,701 | `24a3740b9e0b643e6720279b9a9b48645ed834293652d0582f16f05c860ee3c3` |
| `sft-math-nemotron-math-v2` | `u004.part0005.jsonl` | 300,010,292 | `1a72a60862a93173eb410f7efc0ee54870efd2a50d99ab790d9c2ae2479280f8` |
| `sft-math-nemotron-math-v2` | `u000.part0021.jsonl` | 300,037,529 | `bf1ac418d9395d0e0b2431c559f35906380f40a328304ddfeedb518c7926b84c` |
| `sft-math-nemotron-math-v2` | `u002.part0016.jsonl` | 300,018,182 | `0158ad5379d5f79bae733e7925f3bd865e95f06c94043bfd3f574b0a2f0541a9` |
| `sft-math-nemotron-math-v2` | `u003.part0008.jsonl` | 300,003,460 | `d19b5306709e0fd2518bae9c6ccb1478f28ede6799b6de91233b7f24254d6b3e` |
| `sft-math-nemotron-math-v2` | `u001.part0010.jsonl` | 300,037,230 | `974e209bcd9ce9a9e982c35017ae240349dbea94daf0ef65b05875450585a776` |
| `sft-math-nemotron-math-v2` | `u004.part0006.jsonl` | 300,003,386 | `beccea7e23abaf5c88fbe9000b7dd174c8081781d9595710fa3508c620b6fcbd` |
| `sft-math-nemotron-math-v2` | `u002.part0017.jsonl` | 300,017,322 | `ecd7b3c15f4d0058c039a06f1c7d30a24b62670cda76e917450dec49feca7cbd` |
| `sft-math-nemotron-math-v2` | `u000.part0022.jsonl` | 300,068,376 | `2e1502d9c40c82ecd598643e7b26c367ed9d760f0d1f48f2cc52daacd80c2420` |
| `sft-math-nemotron-math-v2` | `u003.part0009.jsonl` | 300,004,548 | `36c5dbc4cbe62932cebecc5291ee3ad35ed8817085674369cfc0069de4418795` |
| `sft-math-nemotron-math-v2` | `u001.part0011.jsonl` | 300,020,724 | `1246095fe9feede4a8a0bf997a76e22434297198fb7f7b741fec5cb016f86a63` |
| `sft-math-nemotron-math-v2` | `u004.part0007.jsonl` | 300,007,170 | `a089ce0c374a4bf68feffdc46177b49380ff9a3cb710e5c4159e939ea5f6c361` |
| `sft-math-nemotron-math-v2` | `u002.part0018.jsonl` | 300,030,343 | `6da9ded2c681d4955c8c2b5dd4761be9db4eb21de0481c3e7ac689cb3daa2367` |
| `sft-math-nemotron-math-v2` | `u000.part0023.jsonl` | 300,035,099 | `e3997b1c4864b1e54ef56e7bd7939daf012eae3d7cd1b984e763f167fdcf7dbb` |
| `sft-math-nemotron-math-v2` | `u003.part0010.jsonl` | 300,000,462 | `a0f661d27d29e8fb797cb0f73f13c1c6e9a098e1057f4f1fc8b635b0b2fe9262` |
| `sft-math-nemotron-math-v2` | `u001.part0012.jsonl` | 300,002,527 | `b5646b154b084e160aad5556d93fc5272b003215991c7bded5229a692524fec4` |
| `sft-math-nemotron-math-v2` | `u004.part0008.jsonl` | 300,022,684 | `1a2b6e3c8f2ccc475c333e595e367e9e2e6074f0b244a8664156751bd5e33f44` |
| `sft-math-nemotron-math-v2` | `u002.part0019.jsonl` | 300,017,610 | `8eb8ee3972d256a198efbeb99b2201d9618a3a70f4570ac16dd9d8809a1fc9a9` |
| `sft-math-nemotron-math-v2` | `u000.part0024.jsonl` | 300,008,452 | `1d627b8f6ef90d8730db6947ec0dc844bfcc38441199b2faf71b02ec4b7b73a8` |
| `sft-math-nemotron-math-v2` | `u003.part0011.jsonl` | 300,004,269 | `836618c7e1c2c7b1a7f739a763d2e35351433e949dfdbeb97639fbb6d4435176` |
| `sft-math-nemotron-math-v2` | `u004.part0009.jsonl` | 300,002,905 | `0a4259b04cfc2a8552412870f7ffe7104efe6ddf14acee5ba6f47552b8394fcf` |
| `sft-math-nemotron-math-v2` | `u001.part0013.jsonl` | 300,012,063 | `38068266f4dd0e2939a7ec3dfb9ba87ea1d224213a2425b00b3a18448f06488f` |
| `sft-math-nemotron-math-v2` | `u002.part0020.jsonl` | 300,007,202 | `0672cb86879e5fc6e2cd9a77619549172d540b3e7b78ffae31a6d7a4386aa851` |
| `sft-math-nemotron-math-v2` | `u000.part0025.jsonl` | 300,083,835 | `7b08e2cf35a830d9370cb9fb540c3e5147740a28f7ea8403e6ed6399fa1f92d7` |
| `sft-math-nemotron-math-v2` | `u003.part0012.jsonl` | 300,002,215 | `79be7ce551470cdc834e1490e9f0449c32b1267eeef485ca242a17f4a6fd20a2` |
| `sft-math-nemotron-math-v2` | `u004.part0010.jsonl` | 300,001,538 | `b423a347cdfa8a81e8943b1a3a8ffd6f78290c1b766f5870261ddf948d3301b6` |
| `sft-math-nemotron-math-v2` | `u001.part0014.jsonl` | 300,048,995 | `85bf80cdd724250fe53b899687a2ba34574d8abc02db02d2f30fa6cb3d97fa80` |
| `sft-math-nemotron-math-v2` | `u002.part0021.jsonl` | 300,030,922 | `6856e6de285485d255ae4b10611c27375df875b2578ec16a0c22142949918f4b` |
| `sft-math-nemotron-math-v2` | `u003.part0013.jsonl` | 300,000,696 | `4d7ec883272fc7d8bf447bff4705f485be76c443de16c929995b7e95b12bf5d2` |
| `sft-math-nemotron-math-v2` | `u000.part0026.jsonl` | 300,001,545 | `46b798ef5739a2b5f2e901f8537eb6ef4ef71f3b2d132d92f70f7f7c9dd919fc` |
| `sft-math-nemotron-math-v2` | `u004.part0011.jsonl` | 300,000,151 | `21fe2229ee766081f4457d04aee654da376cd99f81462e3d1f7ad8a1bf47cbb5` |
| `sft-math-nemotron-math-v2` | `u001.part0015.jsonl` | 300,059,827 | `dc1d8eed108bb1653c22793b74f84907ff7c8680ba67aa87603e67983a8503b9` |
| `sft-math-nemotron-math-v2` | `u003.part0014.jsonl` | 300,001,229 | `6225fd65e7918b7683fe347864b6fc7951b6f1eddc53bfa67d14b1c1ec2d71e1` |
| `sft-math-nemotron-math-v2` | `u002.part0022.jsonl` | 300,142,910 | `7fe5e9b20c9ba2a9212b1232550a9f45ab0b534336321b8f2fb0bf06b855a0a3` |
| `sft-math-nemotron-math-v2` | `u000.part0027.jsonl` | 300,043,101 | `15a190b9320b0fbd2739c8d007589f19c3ed94e3714296e8078e4df9853a2b84` |
| `sft-math-nemotron-math-v2` | `u004.part0012.jsonl` | 300,000,159 | `7c063fbf28be706831d331e7436d0dd75fa20d2042a8db56574a76960c097702` |
| `sft-math-nemotron-math-v2` | `u001.part0016.jsonl` | 300,027,127 | `5c0471ee0c554066104849ee6bfb577581f802f466f84e5582752503707b7f15` |
| `sft-math-nemotron-math-v2` | `u003.part0015.jsonl` | 300,000,821 | `371f3eee22e04cb7a8715e0151623661fee902cfb6ba91233bb0c58b1b628520` |
| `sft-math-nemotron-math-v2` | `u002.part0023.jsonl` | 300,077,038 | `2c8bccc2739e34293bdef649eba2eef5dad0a4a6440e101609f7e73f52b381a0` |
| `sft-math-nemotron-math-v2` | `u000.part0028.jsonl` | 300,042,702 | `71f08669f934a7ac2b947d4cf0f27b4fdff9417336fd09e6e7c1c6723ae3be60` |
| `sft-math-nemotron-math-v2` | `u004.part0013.jsonl` | 300,006,147 | `b99ee9bcbf63c02543828d300cf3472417e33535afdfb7c2f3cdcd07d9ee4d04` |
| `sft-math-nemotron-math-v2` | `u001.part0017.jsonl` | 300,215,007 | `4b1d7033a6c370b45b175284dabebd63ead51b4190378b98e0fb23f10924e472` |
| `sft-math-nemotron-math-v2` | `u003.part0016.jsonl` | 300,003,495 | `3dd3d2412955e739a968f57525153d93b8f6ab43d8cebaa7d6fab33ffad34247` |
| `sft-math-nemotron-math-v2` | `u002.part0024.jsonl` | 300,009,449 | `4e34b3d521dfe857128a4d6d02e978761752889b787108b37a55ec162b466246` |
| `sft-math-nemotron-math-v2` | `u000.part0029.jsonl` | 300,015,593 | `6f72e63c61328c64a6cb59dd7f25be92c5cc0eeac96eec7a30a5beaba51eea3f` |
| `sft-math-nemotron-math-v2` | `u004.part0014.jsonl` | 300,003,695 | `a0611177b6dbd66f72fc43176bed6fe1f6ff91fa0cbcc0116cbe273e2a76d5ea` |
| `sft-math-nemotron-math-v2` | `u002.part0025.jsonl` | 300,021,683 | `26206030bea45721d1dbed825a42bfb18c2e01fb5aed16099d8975c631ef1074` |
| `sft-math-nemotron-math-v2` | `u001.part0018.jsonl` | 300,087,989 | `6cca56f9471094e5f5a9848b94609653a7f3709cd3bb8b416934bd70b2d105e4` |
| `sft-math-nemotron-math-v2` | `u004.part0015.jsonl` | 300,004,392 | `4ff1e2e33b681fe838546c9889f4dcf1d2f18f5e23627e9efd218ea2d8cfafb2` |
| `sft-math-nemotron-math-v2` | `u003.part0017.jsonl` | 300,001,122 | `dccaba5261ee71d9d15855d5b9a8c5a579711594e9972875743be2ec571e4dce` |
| `sft-math-nemotron-math-v2` | `u000.part0030.jsonl` | 300,011,614 | `11b2fa14174818a826950ad5d0b803e61fb9968945138c4084db34d53cce70e8` |
| `sft-math-nemotron-math-v2` | `u002.part0026.jsonl` | 300,024,983 | `6c4bf6a36df8da2c91b78d5c86ff0dd0bb85eeb84340a7ac22757871d28d772f` |
| `sft-math-nemotron-math-v2` | `u004.part0016.jsonl` | 300,002,892 | `a1a70cf36cad432bcfa035d8beb6d646e92c000f154c9596d4881c853dae3f03` |
| `sft-math-nemotron-math-v2` | `u001.part0019.jsonl` | 300,009,730 | `7493d93fe2d27ed47d76fdaa5edeea04034f4cdac093478847e41bdfb0936087` |
| `sft-math-nemotron-math-v2` | `u000.part0031.jsonl` | 300,034,160 | `4bf91498551d6ce6ba8bc425c5f031aa88926dd2bba4ea8a1a455588b4358237` |
| `sft-math-nemotron-math-v2` | `u003.part0018.jsonl` | 300,002,291 | `aabcde81f565f41c8ae3b2c31138905d7d0dc5914ff419add836e0fe40b051e3` |
| `sft-math-nemotron-math-v2` | `u002.part0027.jsonl` | 300,033,763 | `ab97f5d7e222922f4da4a1942c6a7d59997a3f7f6625eb5b05bf7ad81a528732` |
| `sft-math-nemotron-math-v2` | `u001.part0020.jsonl` | 300,034,465 | `4b7e419623174f80d8b78bf452648295999cf364b0e105b2d434b863e0c68bd7` |
| `sft-math-nemotron-math-v2` | `u000.part0032.jsonl` | 300,049,395 | `5b8127ba68c58803476eb16b2f6364a6fbecda168b954295c9bab63139a47b6c` |
| `sft-math-nemotron-math-v2` | `u004.part0017.jsonl` | 300,003,419 | `152975f00bc1033bc6ed9a28c0f660a7e594bbc69ff93390031c4b8b4ee58ae1` |
| `sft-math-nemotron-math-v2` | `u003.part0019.jsonl` | 300,001,996 | `a7a3f8d286dd39cf5b7a251351bb58db855b794914296a98906600c611e42b76` |
| `sft-math-nemotron-math-v2` | `u002.part0028.jsonl` | 300,002,350 | `f5a2436339f3804e0013144c231a13d19bb4236019244f51af17d1bf633a2781` |
| `sft-math-nemotron-math-v2` | `u000.part0033.jsonl` | 300,012,485 | `39ac12d30efaaff7dbce4f81513a39f720cdee545e84dd65ad826c7bddfc52e3` |
| `sft-math-nemotron-math-v2` | `u001.part0021.jsonl` | 300,069,914 | `8f5053be5319a0aa9775df1f6b602a9118f60b9924988eb3df8836d5bcc18c61` |
| `sft-math-nemotron-math-v2` | `u004.part0018.jsonl` | 300,012,411 | `34e390a1880d0a95b0ca573244520fefa40a92dc411668f3095a8470bafe7d81` |
| `sft-math-nemotron-math-v2` | `u003.part0020.jsonl` | 300,002,053 | `eb1daead21d3b080e65bbb5c1245722e349fce8627974a556acf434c6f8f3b8b` |
| `sft-math-nemotron-math-v2` | `u002.part0029.jsonl` | 300,002,341 | `6bc235d3ad2358ed9b8ff52dcac7b5b9c3fa784b8690f2ed3db7ebb15ee015fe` |
| `sft-math-nemotron-math-v2` | `u000.part0034.jsonl` | 300,023,387 | `3d220738e5fd58ffa56e134c358c5c14fa042c4d4fae3340277d62e50ebf03f4` |
| `sft-math-nemotron-math-v2` | `u001.part0022.jsonl` | 300,064,419 | `2ad080a032167d342fcbfba7230fb2de851ca08398fe29fbef11b8231deb62ab` |
| `sft-math-nemotron-math-v2` | `u004.part0019.jsonl` | 300,002,888 | `172c1828af828f8797f5f840a5d22874fcb5da75158c43de2621a750f3fbc810` |
| `sft-math-nemotron-math-v2` | `u003.part0021.jsonl` | 300,006,908 | `7e4998a7dff1243ce131f34ab72201b630ffa19546c3d31d6437e4c14d734de3` |
| `sft-math-nemotron-math-v2` | `u002.part0030.jsonl` | 300,001,763 | `b01457c6c3bebfc3183032f5116f3cecf3a45f33396d9dc1d3fb222d81a61a5c` |
| `sft-math-nemotron-math-v2` | `u000.part0035.jsonl` | 300,041,384 | `6907447a7b1b8bb1e96b4615c0522ad82a3068980ada8e1e9296aa4e49e102f9` |
| `sft-math-nemotron-math-v2` | `u001.part0023.jsonl` | 300,018,471 | `29eaf8ee473a207ecb9e13fbab164a09a945a0b9b8089662f4d8ecdd8e0b3e1c` |
| `sft-math-nemotron-math-v2` | `u004.part0020.jsonl` | 300,039,469 | `4ecc71aceaaab6b6db0639230bbfc97304b7ce1110fa056d2e2cf325a519911b` |
| `sft-math-nemotron-math-v2` | `u003.part0022.jsonl` | 300,001,886 | `202218e2e30734e075bc79a99fbfaed0b4e8e5b5815c4f15a5128279ad4081aa` |
| `sft-math-nemotron-math-v2` | `u002.part0031.jsonl` | 300,018,712 | `41b754d7c47afb10ad6aba707b343634a4e61a96e3b973893ee699656e9d23bc` |
| `sft-math-nemotron-math-v2` | `u000.part0036.jsonl` | 300,105,148 | `95e970c6ca10f873c823b2f82b0d97dd282958916fe53d07b0f0e164c22439af` |
| `sft-math-nemotron-math-v2` | `u001.part0024.jsonl` | 300,043,309 | `a14b752abb276e0c7dbfeebbbf56b74c231033e763387ef9026245777219f247` |
| `sft-math-nemotron-math-v2` | `u002.part0032.jsonl` | 300,012,893 | `aeafad595496a0d7dfe38e8635570703bf2e25797ac819e732b527f0a41b46c7` |
| `sft-math-nemotron-math-v2` | `u004.part0021.jsonl` | 300,018,437 | `f3fd29bd2ea0dd0aeb2c1e664dea2787ca926af75466d56403764c41c13e15a3` |
| `sft-math-nemotron-math-v2` | `u003.part0023.jsonl` | 300,000,800 | `97645f699317a7dac883b7c4cd450b1f8cd1107646713e44465226fc7f83f5d8` |
| `sft-math-nemotron-math-v2` | `u000.part0037.jsonl` | 300,007,485 | `fc7caa1899a4bdd7f9c130745d3cbd69bfe0dd7808886564b8705ebacb4fe07b` |
| `sft-math-nemotron-math-v2` | `u001.part0025.jsonl` | 300,021,945 | `ec4738b7e1e980e3a598b97c3e74fcd0948477154899bcc57179e564ea5b6963` |
| `sft-math-nemotron-math-v2` | `u002.part0033.jsonl` | 300,001,960 | `e9fb2e6b76b041d4957590b39b1ce968d65350abddeab288e5d9989077664dd0` |
| `sft-math-nemotron-math-v2` | `u004.part0022.jsonl` | 300,025,973 | `f222847ecbacd89f7cac64496797aea1a2e695253fad1c9de28504633fbbebcb` |
| `sft-math-nemotron-math-v2` | `u003.part0024.jsonl` | 300,002,861 | `e7837eb315edeed7305aa26be7aaadfb471757f597978863ef6a9e66dd2faa88` |
| `sft-math-nemotron-math-v2` | `u000.part0038.jsonl` | 300,175,641 | `44d18396e3ef951616d29d5845e46f5af61e0d97968cdcb6a7407d2848658c68` |
| `sft-math-nemotron-math-v2` | `u001.part0026.jsonl` | 300,074,955 | `7f13782f7cc91c2ec3566070268870b6259cf6975e4111d7316d9d8c659016d4` |
| `sft-math-nemotron-math-v2` | `u002.part0034.jsonl` | 300,054,891 | `3b9ecc7c505f8224be078237bedd6078c0a6f52a09b73dbdc23a6d3b88acf7f2` |
| `sft-math-nemotron-math-v2` | `u000.part0039.jsonl` | 300,002,972 | `9d77469f0660406eff1816c2d56f4df5ff7b06b5f56fc67aade93e2fb4696ecb` |
| `sft-math-nemotron-math-v2` | `u003.part0025.jsonl` | 300,005,613 | `9d7311f63765929e2b013cbc3acc9bbd7904ba815c72ece243f2186872f14d48` |
| `sft-math-nemotron-math-v2` | `u004.part0023.jsonl` | 300,009,866 | `28971ce6b8c0017bc1a52d60c18fb0dde59dd8d6b3436757e9469f296530be90` |
| `sft-math-nemotron-math-v2` | `u001.part0027.jsonl` | 300,031,425 | `d2f995a62e2522245e4db46ea03704b532e14fb6eb185ddd00189e3c6ce9b936` |
| `sft-math-nemotron-math-v2` | `u002.part0035.jsonl` | 300,011,836 | `603beb1ba5bd34699ad05c32b5db0a28e117c15ef3e292508b7f7bea05ef4cf0` |
| `sft-math-nemotron-math-v2` | `u000.part0040.jsonl` | 300,022,978 | `cec994308388b3be0936b293cea4e891553381e09afba7e6d6dad03fbbe6a636` |
| `sft-math-nemotron-math-v2` | `u001.part0028.jsonl` | 300,016,804 | `e12057cd6d3a97683acf51445c3d13b4602001343922403645571e02a073b852` |
| `sft-math-nemotron-math-v2` | `u003.part0026.jsonl` | 300,002,880 | `11254b77ece69bea23ce1cf508087db0f85d36d10ae383394313a80ff1221bf3` |
| `sft-math-nemotron-math-v2` | `u004.part0024.jsonl` | 300,007,348 | `f94907a4ceed9c0ec4cd31cbed28b4db120299756821f579541bd780c7049116` |
| `sft-math-nemotron-math-v2` | `u002.part0036.jsonl` | 300,027,181 | `8458cc93f6c6a0eb83a2b618abc384bf0e8da33e0200dae73a0e830c3f8b5cdf` |
| `sft-math-nemotron-math-v2` | `u000.part0041.jsonl` | 300,064,311 | `871e16f6e7b59b9321a181175c5cb6d94a95bd57193e63105b810e46e1dbc6f6` |
| `sft-math-nemotron-math-v2` | `u001.part0029.jsonl` | 300,001,657 | `5d36d5ff228704b93ca6dcc2b9c1340f95adccd43da23ec5ccd02fc3ae8700e9` |
| `sft-math-nemotron-math-v2` | `u004.part0025.jsonl` | 300,008,391 | `d3a6d9147b35dbe28a9b14efa24a463f41383e94ef16bb58f79adce79adfad3e` |
| `sft-math-nemotron-math-v2` | `u003.part0027.jsonl` | 300,000,935 | `f1c57147c1e4ea9514cd5c8bb221e912b2a0f7dec4b1e61b5302c71d26e57a40` |
| `sft-math-nemotron-math-v2` | `u002.part0037.jsonl` | 300,028,738 | `a6634194cb3b3071f8c6834348573bd8d6653eec14ae9043fd177db8404eb45a` |
| `sft-math-nemotron-math-v2` | `u000.part0042.jsonl` | 300,210,149 | `ed45156c3002a7193ea31c1c203b78896aa94b8f0bbd48482e7346839944e6de` |
| `sft-math-nemotron-math-v2` | `u001.part0030.jsonl` | 300,043,685 | `f36cfaa3bed9f8e7c9fce641d82aacd9874c32a4e5f296211e77524a23e273ff` |
| `sft-math-nemotron-math-v2` | `u003.part0028.jsonl` | 174,186,046 | `cc6719c9018e4f3ca69a18c8342cb11529d8e0f11f921007f61227d5730413ad` |
| `sft-math-nemotron-math-v2` | `u002.part0038.jsonl` | 300,001,413 | `4ca249ae88e970e578913424b96d967ce69a8da2e6a78dd196b6b1e1d6259e36` |
| `sft-math-nemotron-math-v2` | `u004.part0026.jsonl` | 300,003,086 | `b61a65ba7d369aba0fa7f5da17e1d9c5cc66c6fd708b4c0d9eabf604c337c2c2` |
| `sft-math-nemotron-math-v2` | `u000.part0043.jsonl` | 300,016,168 | `bb515abc07e3a685e8d3b30653756d570995d0a9edff0524c4920d4c955dfd68` |
| `sft-math-nemotron-math-v2` | `u001.part0031.jsonl` | 300,000,699 | `3c2f5081b61dbc81081eaf90b26866670b326db02a703385dd98facdff096e9f` |
| `sft-math-nemotron-math-v2` | `u002.part0039.jsonl` | 300,153,023 | `e83b12229da5828493f9a0fbd5f71e84c5edc2e8535f1918bfa29252fb721e71` |
| `sft-math-nemotron-math-v2` | `u004.part0027.jsonl` | 300,045,842 | `d116e64b94e0fb2d0dda1bc164c970882e8716b0c4a589927a8df5d5a283cba4` |
| `sft-math-nemotron-math-v2` | `u000.part0044.jsonl` | 300,020,135 | `230166906117595b77b751d263f6c5eab587ff694f6ef8f3e4ee740d9732a4df` |
| `sft-math-nemotron-math-v2` | `u001.part0032.jsonl` | 300,032,875 | `b7cddb3b05d29e2b9518a6311162c7f3c827fcd2f0963f2022699ef65fee8fa7` |
| `sft-math-nemotron-math-v2` | `u002.part0040.jsonl` | 300,064,946 | `c676bb6f2e08494ac8617c687e4d177904727edfee0d0c0673790c293c17a68c` |
| `sft-math-nemotron-math-v2` | `u000.part0045.jsonl` | 300,037,769 | `34620ef13099006451ae9ea31b5e230eacf2890d39e71b268c519955cbd01333` |
| `sft-math-nemotron-math-v2` | `u001.part0033.jsonl` | 300,002,970 | `230227aa18e87a35058298bc58b24cf95102826901bd24ffd0f2e6cf3f3ab88e` |
| `sft-math-nemotron-math-v2` | `u004.part0028.jsonl` | 300,005,156 | `613dd48e150937fc93b46149ae7402624c43f9513415d240aab44a74a5424450` |
| `sft-math-nemotron-math-v2` | `u002.part0041.jsonl` | 300,056,885 | `d272691ee995d3a2b9012627eb225b24dc96f9da167f2931b92e2241af695f05` |
| `sft-math-nemotron-math-v2` | `u000.part0046.jsonl` | 300,057,911 | `7f1d5d5f49a0e560c109212bf020b13bd7b23ad92099e33725ad70bae11d6f83` |
| `sft-math-nemotron-math-v2` | `u001.part0034.jsonl` | 300,016,043 | `d5956c292224d3b1f913d79d3becaa826200fc98fef70eea9de378aa3fb2d16e` |
| `sft-math-nemotron-math-v2` | `u004.part0029.jsonl` | 300,007,948 | `68e7b2e2a528ce53a776a4e43098a6b227e578501b0cd1d8b32d96392063cc1c` |
| `sft-math-nemotron-math-v2` | `u002.part0042.jsonl` | 300,022,459 | `7065fafdca2cbbae3d0613a9e0ffd3d17927d823f1c6fffbae35eea714d26dfd` |
| `sft-math-nemotron-math-v2` | `u000.part0047.jsonl` | 300,048,340 | `5dc55cc4ee29739f5ede3d67be47201a4efbaa7cdfbc9a11098f54aeb4357fd7` |
| `sft-math-nemotron-math-v2` | `u001.part0035.jsonl` | 300,033,341 | `9be933f0585475a0bb7c296c25ede87c65d2f22dd5493cad293efad8bbcba9d8` |
| `sft-math-nemotron-math-v2` | `u004.part0030.jsonl` | 300,012,706 | `3a967cfc2702212f8a702bd481873dcc51fa1edf301c8e657b2cecfb153804f2` |
| `sft-math-nemotron-math-v2` | `u002.part0043.jsonl` | 300,004,428 | `01ea8e88d53a5a7f8a5f9f5467d532e86b2dbfce1661419d9368e9b10d071eb4` |
| `sft-math-nemotron-math-v2` | `u001.part0036.jsonl` | 300,073,675 | `d6233417dbfc0a0cb57de7a0c646eb840534d108664294b3bd21dff39d69ead9` |
| `sft-math-nemotron-math-v2` | `u000.part0048.jsonl` | 300,015,019 | `b2b4122203f2880a2fe47f287e0b141385dec2361c1d43240a7bdeed22f77bec` |
| `sft-math-nemotron-math-v2` | `u002.part0044.jsonl` | 300,014,879 | `cdac0a9485d5f5f3ae0fdbba0388e094265244abd720f7fe1b7b91183ac9427e` |
| `sft-math-nemotron-math-v2` | `u004.part0031.jsonl` | 300,002,399 | `68a4cd95667010f7f6c2cb97aebc4418aec5ad3eff7d0ffcb4d2af40e0bfb038` |
| `sft-math-nemotron-math-v2` | `u001.part0037.jsonl` | 300,028,579 | `073ebf3a7d8ac036852615c4e58d83d2e2ac8d904d238ef8c7b60a32034e76cb` |
| `sft-math-nemotron-math-v2` | `u000.part0049.jsonl` | 300,093,566 | `70140e04d4973b605593227bfe1e4449185cc7018c3540180a08cc4b870c81e9` |
| `sft-math-nemotron-math-v2` | `u002.part0045.jsonl` | 300,007,947 | `88152cbe75d98fd6ac1f4cc6ba5fd7de0951f973bf7eea164ef928b01ee64660` |
| `sft-math-nemotron-math-v2` | `u004.part0032.jsonl` | 300,001,698 | `f17df65a5a781ad2324b720178e67368a8f04d7f539fd0438ef63593d80a4238` |
| `sft-math-nemotron-math-v2` | `u001.part0038.jsonl` | 300,000,741 | `3741fdaf12c241c335d802c9e9c67cdffa52a1df85e040d3d058457b47862eb6` |
| `sft-math-nemotron-math-v2` | `u000.part0050.jsonl` | 300,050,364 | `19fd5521837e3317afcd6970b673941f8f795c16f0deb8c74b98e3981c97ba81` |
| `sft-math-nemotron-math-v2` | `u002.part0046.jsonl` | 300,018,675 | `6ea7e6eb541a19f754ecb117e8da932488ac5857fdd76be1ba34cd1449c1d5f6` |
| `sft-math-nemotron-math-v2` | `u001.part0039.jsonl` | 300,004,036 | `db4c10b974a3b2d1030e04214002fee867b5ab6f2f326b0addddc78f75c17484` |
| `sft-math-nemotron-math-v2` | `u004.part0033.jsonl` | 300,022,510 | `9228d4c1af64c91dd0903c2079643ae4ec1873cec3dc2a20f301d19add4af6fe` |
| `sft-math-nemotron-math-v2` | `u000.part0051.jsonl` | 300,012,251 | `8e165a7d823d99c19ce5e67229248862ccf15ea11627244a67ae71450b94edfb` |
| `sft-math-nemotron-math-v2` | `u002.part0047.jsonl` | 300,018,373 | `ebbe2d6ab35bffcc09f6aded360335fa6d7d2199514f8273799970eac0f9381b` |
| `sft-math-nemotron-math-v2` | `u001.part0040.jsonl` | 300,002,188 | `d837bf13d10af1de18ab53ab49322318184c23611e3510d2d1c00579cb37be65` |
| `sft-math-nemotron-math-v2` | `u000.part0052.jsonl` | 300,096,153 | `0e86972a89d7444cdbffd3b4d3fd6649bcedd34529abf086b9dc0e0422b0f3ac` |
| `sft-math-nemotron-math-v2` | `u004.part0034.jsonl` | 300,016,852 | `f4e9274fddb38f388d7e3763f73485aa77bc64b48887b4c0a3117b4886202a39` |
| `sft-math-nemotron-math-v2` | `u002.part0048.jsonl` | 300,005,397 | `72a89288fdba97b16932378ef110f511a08b9bb016d5cc6935b1f72f935ec2ce` |
| `sft-math-nemotron-math-v2` | `u001.part0041.jsonl` | 300,027,862 | `b6b30694c42e58db18b4552781221b21ceec2578ffc18b5f7547421cf0f010e8` |
| `sft-math-nemotron-math-v2` | `u000.part0053.jsonl` | 300,006,662 | `33d2a387e670a318c181bd3b6b54ee901a1f8ebc71e53c4b8184886cfd8653b9` |
| `sft-math-nemotron-math-v2` | `u004.part0035.jsonl` | 300,017,226 | `b0d39163925e9eb48ed78e3522d0b1cc93cafb9bdc2068c83cd206194aa3fff0` |
| `sft-math-nemotron-math-v2` | `u002.part0049.jsonl` | 300,161,935 | `7e00a8fa60f0e9a78fa4ddc75d5f8714b8640c6cc653916b3d94f74e7ac07364` |
| `sft-math-nemotron-math-v2` | `u001.part0042.jsonl` | 300,051,805 | `22fe3fff7942bf556c123f33d6dc31c38f3a2b4e8ea223d7c3bf53dcdd1ebff7` |
| `sft-math-nemotron-math-v2` | `u000.part0054.jsonl` | 300,061,627 | `2b2d4a3c0740fce71db6e4632349fc53f01a9a97635f98887a7ab49fdecdb112` |
| `sft-math-nemotron-math-v2` | `u004.part0036.jsonl` | 300,001,520 | `e2a5b6b985d31cbb53386661b55febd3500fd1aa6b45b8dd9913eabbd8e65b10` |
| `sft-math-nemotron-math-v2` | `u002.part0050.jsonl` | 300,008,230 | `35c94830587515297640ce53175e1ea30da2d5e4c0917ce93bf14bfdc3e247b6` |
| `sft-math-nemotron-math-v2` | `u001.part0043.jsonl` | 300,008,968 | `de447acc051a13afdd30c41ca85aace3d49243d6680a67bdf0eff8916fac1bfc` |
| `sft-math-nemotron-math-v2` | `u000.part0055.jsonl` | 300,004,508 | `d94ca8482b2d2c16190eb498992f78e51e93a52be066088f728e119bc76c8cf9` |
| `sft-math-nemotron-math-v2` | `u004.part0037.jsonl` | 300,000,667 | `00e0dfc76eedc12243305aa5a16c3cd4adbd9d96e318a8a5785dceadc6382bca` |
| `sft-math-nemotron-math-v2` | `u002.part0051.jsonl` | 300,007,876 | `ad276e51300d194c459d20ebb2eb2b88088622988c0b2f935d43b30258c923ea` |
| `sft-math-nemotron-math-v2` | `u001.part0044.jsonl` | 300,088,383 | `c7b0a1c6d22db46112db7517977ca1b87f3a2d5b9c96cd083be2654c77cc3a42` |
| `sft-math-nemotron-math-v2` | `u000.part0056.jsonl` | 300,056,443 | `74a34b1800a17a4b6998afd5a3301feacb0a09a53d2aa32b5bbc3df272428cc9` |
| `sft-math-nemotron-math-v2` | `u004.part0038.jsonl` | 300,001,881 | `7d8d58b601e166aad404801eacde6016c4c80842a742bb0a6adae92a7bad1221` |
| `sft-math-nemotron-math-v2` | `u001.part0045.jsonl` | 300,016,577 | `549969e2f7fd1f217b029bd5ad58caa6639f5574f6110ad9ac027eb3dcb2b67a` |
| `sft-math-nemotron-math-v2` | `u002.part0052.jsonl` | 300,013,637 | `5431582f4801b35433c4b118b7e0ecb16d097ddc7c36acf45cb8840f4e34ed80` |
| `sft-math-nemotron-math-v2` | `u000.part0057.jsonl` | 300,057,595 | `966547d1c494347201bf339787ccbc553d7457f25391b6c2e6ac51c360542ba3` |
| `sft-math-nemotron-math-v2` | `u004.part0039.jsonl` | 300,005,062 | `2c79f5f24934b8bb296fb9f1637f9163e9977439e4a43776e85896cb5135d8db` |
| `sft-math-nemotron-math-v2` | `u002.part0053.jsonl` | 300,131,835 | `18abefe0e7e75cc919cffddb560ae337c66b0f6360ca794815379f83722f0fdc` |
| `sft-math-nemotron-math-v2` | `u001.part0046.jsonl` | 300,020,650 | `6525250e260abd0bedc26bdb9fb0f6f6018f7d0e57ae9b08b5d1b343c5db2999` |
| `sft-math-nemotron-math-v2` | `u000.part0058.jsonl` | 300,012,387 | `21e73fef7fb70a5bc5d8267404c361b5ff3cb620ce25a983af83316b196ed29a` |
| `sft-math-nemotron-math-v2` | `u004.part0040.jsonl` | 300,003,992 | `e181c966da5dd547c93fc9f0c9883a5483b98be0e7c4cdc5be4e7362076d4727` |
| `sft-math-nemotron-math-v2` | `u002.part0054.jsonl` | 300,013,872 | `37a367b1a401e1db7124766e1497f3c554cfb27bfa7fb2a015af4afd16496c78` |
| `sft-math-nemotron-math-v2` | `u001.part0047.jsonl` | 300,002,870 | `af874087e31668eaaed030719c8f98d8c24a6694da187e1badd2ad9506323a0b` |
| `sft-math-nemotron-math-v2` | `u004.part0041.jsonl` | 300,002,492 | `43d96617be1381397e7ce20b3a8a998506246efc0c4d9b19af6f00d480111af1` |
| `sft-math-nemotron-math-v2` | `u000.part0059.jsonl` | 300,092,185 | `438a117909deac95bce78c881bd0a0210f2a98633fc39db15c1a99a883b33baa` |
| `sft-math-nemotron-math-v2` | `u002.part0055.jsonl` | 300,021,658 | `f10f46fb8dcb2470ac258f2a635ab82cca57d9cc63a78f76febccde81dbc7267` |
| `sft-math-nemotron-math-v2` | `u001.part0048.jsonl` | 300,006,725 | `48ba2f3f03d0902490c0da85019142634b9fa1a112fd8ca17ca44842fbeb0fcf` |
| `sft-math-nemotron-math-v2` | `u004.part0042.jsonl` | 300,007,931 | `5378527dae06e6ff61e3226416b468309612234f770cfed8c8e177cb8421c874` |
| `sft-math-nemotron-math-v2` | `u000.part0060.jsonl` | 300,055,267 | `0202fa4ca1e293598ad2916581abccf84cdef94ef306f808a4ca258bcb28b43a` |
| `sft-math-nemotron-math-v2` | `u002.part0056.jsonl` | 300,038,606 | `363febb551f7c60af27ac6d5133336c2f15e96e0fa0eff5c183fcdf2b3451c05` |
| `sft-math-nemotron-math-v2` | `u004.part0043.jsonl` | 300,010,029 | `8dd7e3da031404e312d06b86871a4a558a462fa77ee64f339a885d4e3c29691f` |
| `sft-math-nemotron-math-v2` | `u001.part0049.jsonl` | 300,000,044 | `6419b9e4abf223317660d9a526f0577336b66c8324c3c034174882ea26e4cf2a` |
| `sft-math-nemotron-math-v2` | `u000.part0061.jsonl` | 300,115,306 | `57698401e9fedb556989c8ef00ba5b3ed31321190158f4789fa940038a78d0f6` |
| `sft-math-nemotron-math-v2` | `u004.part0044.jsonl` | 300,010,033 | `624a79314f394c0cfd134b6af7685f2f888aa98b0ce9888974dfae3d97869d89` |
| `sft-math-nemotron-math-v2` | `u002.part0057.jsonl` | 300,072,443 | `39749f6218cdae5f5eba6cdd090a5889c41a41bc91de08154cadea6b08e51a29` |
| `sft-math-nemotron-math-v2` | `u001.part0050.jsonl` | 300,021,255 | `a26bc2cb429cbc260bcfd485f814be788acff2bea96d0994c8135fab186284e7` |
| `sft-math-nemotron-math-v2` | `u000.part0062.jsonl` | 300,071,221 | `f289ad6e1f05dcac0cec10b18fe3b88d91328ffd716ab3252004ccb98f38470d` |
| `sft-math-nemotron-math-v2` | `u004.part0045.jsonl` | 300,004,344 | `9ab317b936525ddfa13ac0298d07657bdfeccde747bab323d7098e43c9121726` |
| `sft-math-nemotron-math-v2` | `u002.part0058.jsonl` | 300,012,916 | `4e7bdf65ac6387f758f5c03514ba6bf2127dee90859c3189fe325fce73744a7d` |
| `sft-math-nemotron-math-v2` | `u001.part0051.jsonl` | 300,004,491 | `9450ca7a5b779205959ae377dce9a1e143e19cb113fea6214fcc21f6f49a8d37` |
| `sft-math-nemotron-math-v2` | `u000.part0063.jsonl` | 300,031,923 | `68a04cf397ecc68e8fa1569815e1ddd8869df83c095d246935596171153b16df` |
| `sft-math-nemotron-math-v2` | `u004.part0046.jsonl` | 300,001,924 | `c8ebfce90f5329119b886fab0c4c652a5d383e71e98f7adb377cf75ac0adec31` |
| `sft-math-nemotron-math-v2` | `u002.part0059.jsonl` | 300,005,630 | `b620794b947f83b65cc4bb71a564c0348815de4b454d4016623ebafb9bd63f19` |
| `sft-math-nemotron-math-v2` | `u001.part0052.jsonl` | 300,038,999 | `8224ada9e646d66ac37f44245ac5227645650737f826c4185aba96fd2ac1c688` |
| `sft-math-nemotron-math-v2` | `u000.part0064.jsonl` | 300,031,238 | `ecebbb4ef4ef5c922c678d536e29ed0d69f846233df6f307a59b8edbf23bea7f` |
| `sft-math-nemotron-math-v2` | `u004.part0047.jsonl` | 300,010,274 | `b833a4b27ee01cd355df4e3267950acc1795101065c347ff1ef55da20c61d392` |
| `sft-math-nemotron-math-v2` | `u002.part0060.jsonl` | 300,071,100 | `865ef0713c00de98c72c1a3fb44a0ae816afce9a351f05c71cd3a17aff76c0f5` |
| `sft-math-nemotron-math-v2` | `u001.part0053.jsonl` | 300,017,829 | `5bede6941aeed05a197b9d4a7f0bcc96ee398a792d4902c934da6dbce9ba565c` |
| `sft-math-nemotron-math-v2` | `u000.part0065.jsonl` | 300,143,053 | `3dcf7ca65105243ada2b9b9407d24e4a5dc64c9285e1e05229a7abe163cd0db9` |
| `sft-math-nemotron-math-v2` | `u004.part0048.jsonl` | 300,009,886 | `11f1735093ab62fa737823e025dcc058a45f94b4d1d6a60a978e6a93b95880ae` |
| `sft-math-nemotron-math-v2` | `u001.part0054.jsonl` | 300,012,196 | `5e58476424b499ef72024b7ffce042fb83a88612f0c8745ac614026af9268b7d` |
| `sft-math-nemotron-math-v2` | `u002.part0061.jsonl` | 300,020,094 | `edc0d7ab1ce4e5c62463b19baf6f8abddf4278e76aa89e1563d5f8148dcf2f4b` |
| `sft-math-nemotron-math-v2` | `u000.part0066.jsonl` | 300,009,024 | `0dbbdee04b47063387c2193923da9154c2af1b0bf9f85cd7bb6e6d6768e58165` |
| `sft-math-nemotron-math-v2` | `u004.part0049.jsonl` | 300,008,411 | `561e391f6da4431c33a9e27ee7cf14f19e6d5e4908b14db1fe8261d4666b0293` |
| `sft-math-nemotron-math-v2` | `u002.part0062.jsonl` | 300,016,740 | `2b6d094ffa1180d2a996706742db5bf31b331a3b9407b256dbf2bbc3051342e1` |
| `sft-math-nemotron-math-v2` | `u001.part0055.jsonl` | 300,108,565 | `7fd0732ba4c91c4ecb5f55be1d8d2846c3f7f12c423d1368f918e82c9d0a5934` |
| `sft-math-nemotron-math-v2` | `u000.part0067.jsonl` | 300,003,970 | `2ca82092d450642f3561c3b4c4cbd0da935dfb155589d1afe48e19fbf5bd1245` |
| `sft-math-nemotron-math-v2` | `u004.part0050.jsonl` | 300,000,950 | `ba8622878cd36b692be7f09ad8e2453b7083368457efb36a34321d9261d09e60` |
| `sft-math-nemotron-math-v2` | `u002.part0063.jsonl` | 300,012,657 | `e1e3377a54e83373cc54029c31a0df171d5af9d9ce59276181b510a9e887314c` |
| `sft-math-nemotron-math-v2` | `u001.part0056.jsonl` | 300,017,843 | `cf829a4f1b6c5997d03b57f39fe8cbb1102227f24917878a3aca90d794658837` |
| `sft-math-nemotron-math-v2` | `u000.part0068.jsonl` | 300,070,584 | `3675d9a29553f0ab14cbf785e3c055b63db740adfd8d931dd3ccdcf45ef0a2fd` |
| `sft-math-nemotron-math-v2` | `u004.part0051.jsonl` | 300,002,632 | `5e4f74f6eb2fa11535c53823c9d232ac551ac9dba95394a6ed797508c88d1644` |
| `sft-math-nemotron-math-v2` | `u001.part0057.jsonl` | 300,014,445 | `0fefed57895d1dd4e0d0f36bc852ef24c93adc5f532350bd5c87d3ff772fb939` |
| `sft-math-nemotron-math-v2` | `u002.part0064.jsonl` | 300,004,677 | `95abfa1d4616013dae02a1062b0ea1f8338a6d9355b45fd18562a2d2eb4e62a3` |
| `sft-math-nemotron-math-v2` | `u004.part0052.jsonl` | 300,013,380 | `e332fa1d75c77d89973ddd533e3d1bd6afdbb175ca811e9cc06adbbb3476932e` |
| `sft-math-nemotron-math-v2` | `u000.part0069.jsonl` | 300,003,149 | `e91d624e44ffcaf516a7547c691981f4f05b64d5906bcbc8430c50866f1e0b82` |
| `sft-math-nemotron-math-v2` | `u001.part0058.jsonl` | 300,052,836 | `cd6cfc553f8a987e87bb3ea481cf264203fb51388524b3b76c5bb4972e75f944` |
| `sft-math-nemotron-math-v2` | `u002.part0065.jsonl` | 300,009,638 | `3d0ab6b21bae2ca63e808a55a08896c7164f0897109fe79fd1c5081fc3739e61` |
| `sft-math-nemotron-math-v2` | `u004.part0053.jsonl` | 300,002,045 | `70b18b1bea90597f552bed1bd4210794cffe89d5f1eec3a84b334746da1425ca` |
| `sft-math-nemotron-math-v2` | `u000.part0070.jsonl` | 300,031,053 | `ba6781df21c94e49ca229a7e3b72e875f0302843634595eea10d09aee7e9da6c` |
| `sft-math-nemotron-math-v2` | `u001.part0059.jsonl` | 300,017,771 | `6c8d5434e61193ea695b2ef08d6f4f66d34ebba37a4acbc9fc04fa5b36564c02` |
| `sft-math-nemotron-math-v2` | `u002.part0066.jsonl` | 300,070,545 | `9e5a372d6636785c2d6502bdcdbd0276dd9808a1ba91f1b0c1f58ccca76cbc11` |
| `sft-math-nemotron-math-v2` | `u004.part0054.jsonl` | 300,006,674 | `65c65c14b26f632bbab6f7db14008884e04db723984473b6a94fff5b4980c31b` |
| `sft-math-nemotron-math-v2` | `u000.part0071.jsonl` | 300,022,898 | `7a1e5f4a84a78a0d6316a463540c101fea1718ddd3009d8de4487104c1eb9c77` |
| `sft-math-nemotron-math-v2` | `u001.part0060.jsonl` | 300,100,845 | `c4ab5636c3074fbb9d366fa08db2b4fd1363c14e88e0d6bb8ce8cae98077915b` |
| `sft-math-nemotron-math-v2` | `u002.part0067.jsonl` | 300,016,934 | `a6d66c18b8a6fede1b9975e702fd4c03f827902fc51ee11994d1ad5c2d69c29b` |
| `sft-math-nemotron-math-v2` | `u004.part0055.jsonl` | 300,000,306 | `fcf932611116f9e67c10ad9f12ffe33684d6550ee7b25d996d26ff10606ca020` |
| `sft-math-nemotron-math-v2` | `u000.part0072.jsonl` | 300,012,322 | `644daf4b61ee1ec30f832fb8b9edffa240708533ae947af42e896bef59a2c7eb` |
| `sft-math-nemotron-math-v2` | `u001.part0061.jsonl` | 300,029,681 | `8662a03091c10310a64cb772eed91d917047755f2154e477b4bae44ededb255f` |
| `sft-math-nemotron-math-v2` | `u002.part0068.jsonl` | 300,000,480 | `f91f63ab6ddccec862f511bdc9ef8a9d5a19f7bc4716cd016fa41f3cf55ce3e1` |
| `sft-math-nemotron-math-v2` | `u004.part0056.jsonl` | 300,001,638 | `f0935f3fa305e29d69a6a540e31f1739a56aa62f5dcf0049bd744ec07afecd8e` |
| `sft-math-nemotron-math-v2` | `u000.part0073.jsonl` | 300,034,122 | `6b24afeb619f988601865d836662e598f1e2985f915e05457b9237bcdf8a052c` |
| `sft-math-nemotron-math-v2` | `u001.part0062.jsonl` | 300,035,440 | `22db6ed4dbcbb9cb8408da8cc4c1ffafd97a87aa7df120e8df0c4b521f710da5` |
| `sft-math-nemotron-math-v2` | `u002.part0069.jsonl` | 300,005,369 | `9394622aa1578e2c24c27798ed64a83f5712632cc1a68710245196f8b2bd2ace` |
| `sft-math-nemotron-math-v2` | `u004.part0057.jsonl` | 300,006,069 | `e0a8d170e9590883a87b4b4fbaa193b3d5007c905798e6582ce8ab27da68650a` |
| `sft-math-nemotron-math-v2` | `u000.part0074.jsonl` | 300,016,017 | `32f615e69cdfbed00dcc7c1653db0a47a44feccee053a318d1d8b7bb88852506` |
| `sft-math-nemotron-math-v2` | `u001.part0063.jsonl` | 300,000,001 | `b75f91879c3b5f717784e8aa29c7ab2e57b646b2caac903cdd4422e112f48aae` |
| `sft-math-nemotron-math-v2` | `u002.part0070.jsonl` | 300,036,251 | `18ed2a06f927047488599f611743ce4d939507c3571f1d889551ac23940ac220` |
| `sft-math-nemotron-math-v2` | `u004.part0058.jsonl` | 300,000,760 | `d7c4ce2986a79618ffee9aff8d8e82a4b0461f3238a6839849918a37591131b8` |
| `sft-math-nemotron-math-v2` | `u000.part0075.jsonl` | 300,072,216 | `85c06663b858a7b02dbfc63feb424e10121956c3e8f6b9dabee48370ca7e5400` |
| `sft-math-nemotron-math-v2` | `u001.part0064.jsonl` | 300,006,027 | `cedb0ed14e4bf3f502ed04382c43079c0ad08585936514c0f16a2b2ed730bbdd` |
| `sft-math-nemotron-math-v2` | `u004.part0059.jsonl` | 300,006,526 | `046303a5a418c01a6084afd433d67e8ba6073c6624514249ab2d324a81225d03` |
| `sft-math-nemotron-math-v2` | `u002.part0071.jsonl` | 300,010,641 | `4e5135e02bd7795deea45ec56f5f7dc972fa096be2452d23cb36db06555c8e9b` |
| `sft-math-nemotron-math-v2` | `u000.part0076.jsonl` | 300,190,030 | `023b84386326d0017baaaa7c27b65a3515127472d4dedae60513015f3faa0d07` |
| `sft-math-nemotron-math-v2` | `u004.part0060.jsonl` | 300,000,910 | `e2f76a6643b243018e187765ac0600815c5fa69bd9d03f9d022e15b0bf8a1041` |
| `sft-math-nemotron-math-v2` | `u001.part0065.jsonl` | 300,003,427 | `8637b553ae091990958707321eb936b5c11adf94de250dc296cfe4c33566c2b7` |
| `sft-math-nemotron-math-v2` | `u002.part0072.jsonl` | 300,021,383 | `ddda69e87e351cb03b20b4e6112b9e64e85647efeb4f05813f2cd1fbd90d9250` |
| `sft-math-nemotron-math-v2` | `u000.part0077.jsonl` | 300,191,617 | `535b958733c15ba2991c7007f8c6e2838d1304841a32decfbd639e4117f76c62` |
| `sft-math-nemotron-math-v2` | `u004.part0061.jsonl` | 300,006,605 | `517c2136939068772024fc89a16aaa278e030e55c70b6beb9a88087cf20b839d` |
| `sft-math-nemotron-math-v2` | `u001.part0066.jsonl` | 300,042,562 | `ee983208075312eb2cefeae9ed2bd2fa885840b88da0bb2e633821039112017c` |
| `sft-math-nemotron-math-v2` | `u002.part0073.jsonl` | 300,042,694 | `8bcccc503cf4c6d34745e06b558b224ad8e84ab832b5c1928358610fe41e7f23` |
| `sft-math-nemotron-math-v2` | `u000.part0078.jsonl` | 300,005,404 | `681c662c01fc46a9b5d01a0c4e2b5afd035a8a8189c88e71844cc6f48bc8d3aa` |
| `sft-math-nemotron-math-v2` | `u001.part0067.jsonl` | 300,007,655 | `2d7266fd069633cc77433fe558f9ce16ff9563ea814a7b945f514e06f94a2e01` |
| `sft-math-nemotron-math-v2` | `u002.part0074.jsonl` | 300,006,132 | `00e5f20b3e1f6c3d6b1d78fc0fa11c94baf93ffb1823347ebd356c73b6e88294` |
| `sft-math-nemotron-math-v2` | `u004.part0062.jsonl` | 300,000,845 | `cf94951c1d8d949687bbbca0da7f65f49fa6ef4f9f1e16bdcdc112280273e1bd` |
| `sft-math-nemotron-math-v2` | `u001.part0068.jsonl` | 300,003,293 | `853ece56597be4759c12476f1ca04005425adb99a545080a0bf7dbbfa8f156f0` |
| `sft-math-nemotron-math-v2` | `u002.part0075.jsonl` | 300,007,444 | `64d76788346c766b206f71c777ff248bbfb50d05fb2aa5f3bfb53868cc19af58` |
| `sft-math-nemotron-math-v2` | `u000.part0079.jsonl` | 300,042,805 | `674e2f73e259053e96ff34d78a5981851a669a20d7bc4f60644fd7ea29707a1d` |
| `sft-math-nemotron-math-v2` | `u004.part0063.jsonl` | 300,002,907 | `6ae32e3cfbe565d70870c6d765dd0e96e82a4e4a7dcfbfa684c94f97c885cae8` |
| `sft-math-nemotron-math-v2` | `u001.part0069.jsonl` | 300,012,698 | `bdfca4d8491ba87e05fbf186371d1076908131f752fc658e830e704740ee775e` |
| `sft-math-nemotron-math-v2` | `u002.part0076.jsonl` | 300,010,545 | `480b28fabc6a22898b7e63dc47f7185440f105053c684a4a45bc0467c50dbc8f` |
| `sft-math-nemotron-math-v2` | `u000.part0080.jsonl` | 300,017,887 | `55f70c9e4ee6c998be4af6c850f3919a333acd883690ab81714cbca95eb91eed` |
| `sft-math-nemotron-math-v2` | `u004.part0064.jsonl` | 300,005,512 | `e42a65dbdd2a2f091dff4424312fa0bcc1ac20ae1ce1372eda0d5714390f0765` |
| `sft-math-nemotron-math-v2` | `u001.part0070.jsonl` | 300,061,403 | `28e04854ec05a4e19a1d25cee3f51cd1ba9495292c58430f6cfbedb66d1283eb` |
| `sft-math-nemotron-math-v2` | `u002.part0077.jsonl` | 300,008,789 | `f298274f187f707cd059f465b0b05f6c99750858cd2ef41d55b4eacdc2c51350` |
| `sft-math-nemotron-math-v2` | `u000.part0081.jsonl` | 300,003,110 | `1d73086081ed9b2dcd4de51c2cc509aae8a69e6a77fba411401d4d8d2fbe9768` |
| `sft-math-nemotron-math-v2` | `u004.part0065.jsonl` | 300,014,756 | `5a7d6c2036c554197631b85aeede7db349f41fefb188d5138f4103794d0f32d9` |
| `sft-math-nemotron-math-v2` | `u001.part0071.jsonl` | 300,007,755 | `dc77fb8b476d672a73b85909e5955b6388922fdda23cca2f3c8292531f5498d9` |
| `sft-math-nemotron-math-v2` | `u002.part0078.jsonl` | 300,016,798 | `a38b7ba5781993acadef10aef71a3d0f71ef94472a2c7e0226653bd72fc6196f` |
| `sft-math-nemotron-math-v2` | `u000.part0082.jsonl` | 300,037,701 | `f1ecbad13dd7fed0d3946542b1ad46b76cf20c27d4def31a0dd3b31499a9a0ab` |
| `sft-math-nemotron-math-v2` | `u004.part0066.jsonl` | 300,014,122 | `61eff3906de7fe7c98f7a968ec22254a7a025ac7bc720c8273894f9d42171b92` |
| `sft-math-nemotron-math-v2` | `u001.part0072.jsonl` | 300,024,764 | `d28ef47f3bfd029af4324bc2ef4c17e318199c6a528dd2c56a7672804e995819` |
| `sft-math-nemotron-math-v2` | `u002.part0079.jsonl` | 300,009,506 | `ee5938aced74c4215eab6ec10d116e37496ed220e59f4ce6a22a393775afc8bb` |
| `sft-math-nemotron-math-v2` | `u000.part0083.jsonl` | 300,021,429 | `f410bfb2c35a86fad766bf98ac5c80cff24f86d333b0564990f4c71dcf0b6b83` |
| `sft-math-nemotron-math-v2` | `u004.part0067.jsonl` | 300,000,957 | `df1cd133f4895f6a2e6f1ddd2656c057a49851abee108080cee6f1ae0cd81685` |
| `sft-math-nemotron-math-v2` | `u001.part0073.jsonl` | 300,099,724 | `00c8a01f09123c32bab6d5e4b4a1edbba4e2e1f7496cdc3490714908bc9ac250` |
| `sft-math-nemotron-math-v2` | `u002.part0080.jsonl` | 300,006,234 | `306b5b1fe8b7c53dc89e25326e7b4e87d06842cd7ef6fb709246d388c6daa5fe` |
| `sft-math-nemotron-math-v2` | `u000.part0084.jsonl` | 300,010,232 | `7d4dac681181b14752404d119cd35c7a839d439d84968458fe6e433a83c6bb1f` |
| `sft-math-nemotron-math-v2` | `u001.part0074.jsonl` | 300,128,142 | `beb873adc41f356f928f8eb188c18799d0106f9fee40463d1a8152245cfc07af` |
| `sft-math-nemotron-math-v2` | `u004.part0068.jsonl` | 300,001,332 | `0af43b13b70cedecac65df21eefeec386e2b7532cb1440eac629872778a0b1e7` |
| `sft-math-nemotron-math-v2` | `u002.part0081.jsonl` | 300,006,699 | `0aba67391ff4abe2ef14b57c208e5bebb291e7996305e64942cbfa1d08871043` |
| `sft-math-nemotron-math-v2` | `u000.part0085.jsonl` | 300,044,921 | `e649657d69291be146f63d4539fa344e6be218183889868d7235f1b9276abfdd` |
| `sft-math-nemotron-math-v2` | `u001.part0075.jsonl` | 300,026,756 | `90515f46c859b990ee3ddf0acf1a9956810561b125e56ab654fb2122d616cbc0` |
| `sft-math-nemotron-math-v2` | `u002.part0082.jsonl` | 300,007,061 | `436817bd21fc37a515bdc71a32ef6b81ce3903d454c70425eb5b247b3b1c3f25` |
| `sft-math-nemotron-math-v2` | `u004.part0069.jsonl` | 300,013,965 | `c2e1ae126f295a6d865ea034079b8673808d73853c69afd2460e0607771c2a1a` |
| `sft-math-nemotron-math-v2` | `u000.part0086.jsonl` | 300,013,344 | `bf47854d128f17f9edbd0bd1b8d681baf127ed5d9a32d81dc4d0ff03e35817f8` |
| `sft-math-nemotron-math-v2` | `u001.part0076.jsonl` | 300,000,024 | `a5cef5f0407b0733ca13e72d63d11d00f4b6be53746ca9e202d38a49eb5d1207` |
| `sft-math-nemotron-math-v2` | `u002.part0083.jsonl` | 300,024,290 | `f6f69997952a86348ee0be37f8bdc5c8874cdd436a620a47ae859a66632b749c` |
| `sft-math-nemotron-math-v2` | `u004.part0070.jsonl` | 300,001,268 | `f0ef4c8c6cede67843e95c303f5873747dc9da8100edcd8819057df08ac0072b` |
| `sft-math-nemotron-math-v2` | `u000.part0087.jsonl` | 300,014,681 | `fab890e4c513feb8907429ff550adc488dab910f5b25588fb4518bd9fe898371` |
| `sft-math-nemotron-math-v2` | `u001.part0077.jsonl` | 300,075,385 | `d5acc164a78134707b2604ba9515b5f9479e0a171730af431e8791e03d8549e5` |
| `sft-math-nemotron-math-v2` | `u002.part0084.jsonl` | 300,026,328 | `25ce327f1eed03f140b850a6d51eb19e5f6bdef2be20f3cf9cd9639a7fe9dcf1` |
| `sft-math-nemotron-math-v2` | `u004.part0071.jsonl` | 300,007,057 | `617073174d43ca481ff88fbd50d560ed396fcab47fc958dce2a3cc263848c4a1` |
| `sft-math-nemotron-math-v2` | `u000.part0088.jsonl` | 300,094,156 | `b5ce669fdc261b632321aeda59898a0e52ab01691dc65d03bb17945b99b55cde` |
| `sft-math-nemotron-math-v2` | `u001.part0078.jsonl` | 300,004,815 | `d4aa7b1562f08656110fa2df68bce7cbb845bda3bc2abb893a1a32b725b30c39` |
| `sft-math-nemotron-math-v2` | `u002.part0085.jsonl` | 300,007,473 | `8491ee1e40bc74b4c65a50369e930fc74305349c1bf7837c218b4e5b19e543f0` |
| `sft-math-nemotron-math-v2` | `u004.part0072.jsonl` | 300,011,753 | `d05a250032f04e28dd18bea12e27a0ec4e9e1b58f0fc51306618fb3f4d81cc15` |
| `sft-math-nemotron-math-v2` | `u000.part0089.jsonl` | 300,031,586 | `00cc0553e50ba17da90fca2d73e04bc284cf71f3f5fe75566cd38317e7516896` |
| `sft-math-nemotron-math-v2` | `u002.part0086.jsonl` | 300,031,545 | `7236a08f868fa66088b802f916a34026cc1e5d00d98ee3408211cc4594f2817a` |
| `sft-math-nemotron-math-v2` | `u001.part0079.jsonl` | 300,019,475 | `843405fc208b9bc89be3d6ae4998e54da21ea51ea26103c9899087f1773e6eda` |
| `sft-math-nemotron-math-v2` | `u004.part0073.jsonl` | 300,008,448 | `625f37775a54d471ccb29ae37191a6b2545a9b677a73a69b1822e4458c7fb221` |
| `sft-math-nemotron-math-v2` | `u001.part0080.jsonl` | 300,007,477 | `d98bce5ed4ae6100316e03b7d34cc7a5dbfc150c6da4ff67d62dd82fb6f6d39b` |
| `sft-math-nemotron-math-v2` | `u000.part0090.jsonl` | 300,070,867 | `ab986118357538670fded9fa1063c3909a543c3f958c34cbb399aa2a5f9ce900` |
| `sft-math-nemotron-math-v2` | `u002.part0087.jsonl` | 300,014,208 | `18a3ef8e894f4aa7058c6b329797b206e0a013169a3c8c875f6c45ca07e7f92e` |
| `sft-math-nemotron-math-v2` | `u004.part0074.jsonl` | 300,024,352 | `770b337ade40eea4cc48af0cbc4ca100da65aba2863c6e3db950d5be7f5b1f30` |
| `sft-math-nemotron-math-v2` | `u001.part0081.jsonl` | 300,002,798 | `e73be13120ffadadf25ddffe8e685bf795b10a3aa92d202134c6b9d2deb7b01c` |
| `sft-math-nemotron-math-v2` | `u000.part0091.jsonl` | 300,004,777 | `e37249a6d28f5bb8105dd7861270daa1a1d81eb4e789ef310fc37250b5545bf8` |
| `sft-math-nemotron-math-v2` | `u002.part0088.jsonl` | 300,005,709 | `dcf11c64c1dd26befa475d99f31e8e93e7a47bc6c25bb03fb5648c26f59a9566` |
| `sft-math-nemotron-math-v2` | `u001.part0082.jsonl` | 300,000,103 | `4b7cd5b2f1c7a0d6085cb474f333a3621677d6f3efe58014f8acba4faa7aa419` |
| `sft-math-nemotron-math-v2` | `u004.part0075.jsonl` | 300,001,610 | `fbbf83b8f9bbbdc58568d03fd502abae660c50e1ad8bdeda83aa2524fb76602d` |
| `sft-math-nemotron-math-v2` | `u002.part0089.jsonl` | 300,022,089 | `d076e984d7c2a0ac2e088ec04578df6cb2e5b147182e710916a863ead5d58db6` |
| `sft-math-nemotron-math-v2` | `u000.part0092.jsonl` | 300,036,366 | `5c8791428d462a0929d5feeed35f09fc2e7fd63ccd840077bd7d37ad173e31e8` |
| `sft-math-nemotron-math-v2` | `u001.part0083.jsonl` | 300,014,304 | `d5d67acb193895d5fc68e560903e6778e659ebd2fcbe4ec7d7799ac05fb7011d` |
| `sft-math-nemotron-math-v2` | `u002.part0090.jsonl` | 300,034,761 | `0faf21584632b087e686cdddccbfa48f35348f836b0ccefc3b54c13c645788c5` |
| `sft-math-nemotron-math-v2` | `u004.part0076.jsonl` | 300,001,554 | `c81b1e9cf6b9afb60d54c97b5b59a1a85f22f905a4116bf5b826b5f7ab1cf6f0` |
| `sft-math-nemotron-math-v2` | `u000.part0093.jsonl` | 300,073,886 | `a72b5ab46c62d9a11c757a1e3b0010a8dfe8f4750c504dc5b4586507fbf3a022` |
| `sft-math-nemotron-math-v2` | `u001.part0084.jsonl` | 300,015,345 | `bf7f8ac1ae1965542343702082098b76622316f0544ad54fc47b4a89914224fd` |
| `sft-math-nemotron-math-v2` | `u002.part0091.jsonl` | 300,040,784 | `90d87fbb35a617d4db06b3939078e79228db3a4b30941824ec9382b4b6fcfddd` |
| `sft-math-nemotron-math-v2` | `u000.part0094.jsonl` | 300,016,951 | `ccc8d78dce7f22e4d84fe81cfd2eb29b001b2755d39dec75c563cd88dfc22fe5` |
| `sft-math-nemotron-math-v2` | `u004.part0077.jsonl` | 300,004,601 | `d8ba0e816373b8cfb5c107c438c06d2dc95a45fa11edbed4fb91aff5a7fa6217` |
| `sft-math-nemotron-math-v2` | `u001.part0085.jsonl` | 300,042,134 | `5c5ea8577e1b9e5311e90466f6d0b014b43d9328d424215dbb15abc78091f34f` |
| `sft-math-nemotron-math-v2` | `u002.part0092.jsonl` | 300,092,934 | `b188ae03a4712d31bd45fbd3c1df46917f06695e1e36c8b0bba295a08000c551` |
| `sft-math-nemotron-math-v2` | `u000.part0095.jsonl` | 300,060,459 | `009edf0764baa5e05db9ef5bd9100a70be2d2562710b080d49bef47b75224f70` |
| `sft-math-nemotron-math-v2` | `u004.part0078.jsonl` | 300,001,399 | `42273a3179066a4c389fbaa12698ba307cd5224e69c4f1ba3e4214d79875f131` |
| `sft-math-nemotron-math-v2` | `u001.part0086.jsonl` | 300,017,847 | `d12c0253d5a375760f4c3695eae6120f501b67d65d5ccacbdcea4dae866e1254` |
| `sft-math-nemotron-math-v2` | `u002.part0093.jsonl` | 300,020,760 | `bd1f6615335e1b560a15282c57eb579383bd8eb33e00a4e255992dcb3097bdf8` |
| `sft-math-nemotron-math-v2` | `u000.part0096.jsonl` | 300,086,765 | `4d46131684f96797cc03ee793ca3a93efd0ad73d1f12bc6463a50819ab318087` |
| `sft-math-nemotron-math-v2` | `u004.part0079.jsonl` | 300,002,662 | `7bcf1b3623a0624698e19af4e540468ce5f9721dac2c0ba226d78081666843b3` |
| `sft-math-nemotron-math-v2` | `u001.part0087.jsonl` | 300,018,481 | `b4fdeef772ad494668f2ed53b628298adb56a42d15a3a0bc5f10e4c57a2ca781` |
| `sft-math-nemotron-math-v2` | `u002.part0094.jsonl` | 300,000,496 | `bd5082394c2cec83179c3c4c824c14a4a2733be329adef5d98391f637e0570a4` |
| `sft-math-nemotron-math-v2` | `u000.part0097.jsonl` | 300,074,781 | `8d429e702a1c1f406a2c01133e131fc9da88560711a3b0cc6aecc27558225d80` |
| `sft-math-nemotron-math-v2` | `u004.part0080.jsonl` | 300,006,668 | `075b8316cf644d8ba3f400d9ed95d80b6a467e61e93252a315e8de2c54f67e1e` |
| `sft-math-nemotron-math-v2` | `u001.part0088.jsonl` | 300,043,845 | `8e12db83d89f7fadedbba3d4994964f74b2e5a0e3b5758e1912a4527b5b46a27` |
| `sft-math-nemotron-math-v2` | `u002.part0095.jsonl` | 300,008,882 | `22b4fc64caafbd6cb7af2d542ca3f6d056f959cb4e70eefa2828cc16d0acaa1f` |
| `sft-math-nemotron-math-v2` | `u000.part0098.jsonl` | 300,044,217 | `363841f34286e0ee7dfb10a2914d9f7d735a486e2807030e282f93ab508417d7` |
| `sft-math-nemotron-math-v2` | `u004.part0081.jsonl` | 300,008,897 | `9326b0d360e7d036089948e637d5e00539eae5a56dd50c0e96e98042ee2d5139` |
| `sft-math-nemotron-math-v2` | `u001.part0089.jsonl` | 300,076,690 | `ce5f1ab6944253de838a004d6c5b08a34bf08cf2c507776ef2d551f591d420a5` |
| `sft-math-nemotron-math-v2` | `u002.part0096.jsonl` | 300,012,541 | `1ebafe57e0763e82069b69f730d77f92f0b551ec166e3b2663509c03638d638d` |
| `sft-math-nemotron-math-v2` | `u000.part0099.jsonl` | 300,074,055 | `9c0e90493fd4cf193c31f5b13436c5aea3168c440220f25afd02144e373e6165` |
| `sft-math-nemotron-math-v2` | `u004.part0082.jsonl` | 300,000,367 | `c4528edde0c750eb90984aaeb3248b473e8425c402d3f3ec538bffae8e0b63b0` |
| `sft-math-nemotron-math-v2` | `u001.part0090.jsonl` | 300,061,879 | `1d36932af817d891a432d3feb00a04373275dee4d2418277ee144b2f32d7629b` |
| `sft-math-nemotron-math-v2` | `u002.part0097.jsonl` | 300,136,194 | `01e89ffeef0e44868d71a10edc29cc81ea7f8df49df56d219fda9b1ed5e31b78` |
| `sft-math-nemotron-math-v2` | `u000.part0100.jsonl` | 300,115,151 | `96cc57c5f38f88f283e286e4ece2b98efbf8da8a8757b55fdbbdf24ef49cf39b` |
| `sft-math-nemotron-math-v2` | `u001.part0091.jsonl` | 300,008,602 | `c86ffee86c5beb607fab66ce4e44706027d6e92118a6af236ed96868f23bfb3f` |
| `sft-math-nemotron-math-v2` | `u004.part0083.jsonl` | 300,005,313 | `66bfb1f022d3d8faac0352d07a86a4477982b4ac3b4074398151f56f14bbda7e` |
| `sft-math-nemotron-math-v2` | `u002.part0098.jsonl` | 300,002,319 | `de5fe1dee7f95adb491b9a31faf437d7405f1de478216e2497eb7bcf8ecf3c00` |
| `sft-math-nemotron-math-v2` | `u000.part0101.jsonl` | 300,046,998 | `48be2d032f06e6cb3ac5f659e617ea27f9e4e2a082bb32311ea72726c9dbe91e` |
| `sft-math-nemotron-math-v2` | `u001.part0092.jsonl` | 300,042,936 | `0ade51ac94d946b671545ddd4cbf7b1af492e3d7344b96934007fb1590cbe67b` |
| `sft-math-nemotron-math-v2` | `u004.part0084.jsonl` | 300,000,630 | `26efb6656253f14b9493cb1e280cf34135541daf75ab5e35f8b69923afdfa620` |
| `sft-math-nemotron-math-v2` | `u002.part0099.jsonl` | 300,056,909 | `f50e122f1023373919e31d0752ae7cd9d22e0e4d191e57f76ff27cffac04529f` |
| `sft-math-nemotron-math-v2` | `u000.part0102.jsonl` | 300,028,924 | `d412f18026fbd29d7d3d3327e14e2c0fd342adebef2e2e1ca788b7e299f6c40f` |
| `sft-math-nemotron-math-v2` | `u001.part0093.jsonl` | 300,021,858 | `a0ae29ca3330cb37202fe9b5285dd944bc1b05ccb343e9d01581ad0ff6463bb3` |
| `sft-math-nemotron-math-v2` | `u002.part0100.jsonl` | 300,001,017 | `80cabe1b4ed53bf3f5f6291baeb54b8f49d364db8ca44353af07505c2d33375d` |
| `sft-math-nemotron-math-v2` | `u004.part0085.jsonl` | 300,000,798 | `441640264a852099de8c812129ab4dcf4a663c5ea5f0916d263d2f300a973d5d` |
| `sft-math-nemotron-math-v2` | `u000.part0103.jsonl` | 300,014,898 | `50e0b5464235dffbd05aa80cb3dbdf597623f8aeee093e58a8e4c8e778288c22` |
| `sft-math-nemotron-math-v2` | `u001.part0094.jsonl` | 300,025,778 | `ce7feb682bf7605bac9f778ae3e2a8484d55ced0b2e53d9fe1b0eaae8673edad` |
| `sft-math-nemotron-math-v2` | `u002.part0101.jsonl` | 300,065,021 | `35f207815f36d911294e1185d652a8546e1a16ec670d3219dc4758546b070893` |
| `sft-math-nemotron-math-v2` | `u004.part0086.jsonl` | 300,001,757 | `3a80de25ff06c76d1439797bac3b7b55adc0e72844584391ed61fd82642f94fe` |
| `sft-math-nemotron-math-v2` | `u000.part0104.jsonl` | 300,009,670 | `48219df02babf10486f61dd4b75bbdd3ad67892e56d7feed65a1ce1658291291` |
| `sft-math-nemotron-math-v2` | `u001.part0095.jsonl` | 300,050,298 | `1be6cdca656747d8f99de4f6b321147d3fbd4f646e21113310ac8216e2efdf1e` |
| `sft-math-nemotron-math-v2` | `u002.part0102.jsonl` | 300,033,926 | `d5caac553193a5582a598624ca7a3a68ae120df13f4530d7a80fe4304ca1b246` |
| `sft-math-nemotron-math-v2` | `u004.part0087.jsonl` | 300,002,519 | `5d81cf5db5fd9672f1e536e4d0f4c19f0ea6c84fa3c4ab606ac8b17350178fcb` |
| `sft-math-nemotron-math-v2` | `u000.part0105.jsonl` | 300,005,433 | `740c086529a94beb55df08d215bf62a7a70abfb31ad129a9d6abc74a0744089a` |
| `sft-math-nemotron-math-v2` | `u001.part0096.jsonl` | 300,043,225 | `ff25740ac1d510b5cd55cb2c0e86481e27ab637f81b79f980e509b5ffa54ba42` |
| `sft-math-nemotron-math-v2` | `u002.part0103.jsonl` | 300,043,142 | `a0109f310e85c1874c5f8c5fa905981fb72c2b5e4bbf9b5d9da55d998e92e750` |
| `sft-math-nemotron-math-v2` | `u000.part0106.jsonl` | 300,072,696 | `3a5103b0ad383771a9dedadc7cea1479eacc0cd05e9863fa8a0cfbb9c44e13b8` |
| `sft-math-nemotron-math-v2` | `u004.part0088.jsonl` | 300,013,356 | `2b1ad40f85f910ba1a58c87422cb7f551dddec7791f21b4035c68ea30769b3c5` |
| `sft-math-nemotron-math-v2` | `u001.part0097.jsonl` | 300,038,573 | `2f8a52b0aa01ae297ed21b4b6509be18f26b01584391e36948e50391462de1cf` |
| `sft-math-nemotron-math-v2` | `u004.part0089.jsonl` | 61,921,621 | `d37361e0b5220884b00cb482be51b262d84635c003b01d5a27ec1543347cfae7` |
| `sft-math-nemotron-math-v2` | `u002.part0104.jsonl` | 300,019,806 | `214a736712268593f88a11d0248ace2328ad738480a6c4f67af1ca3305991288` |
| `sft-math-nemotron-math-v2` | `u000.part0107.jsonl` | 300,061,208 | `5008042b50be23396fb7d74742bbe4cb4527407d1a6969b9947af54abff4b793` |
| `sft-math-nemotron-math-v2` | `u001.part0098.jsonl` | 300,011,225 | `ac168921a6277ee2aec67d58dbaebee444b68e003b8b483a8f75bbec2e615313` |
| `sft-math-nemotron-math-v2` | `u002.part0105.jsonl` | 300,002,878 | `6e6fbfc8b998cee61e8ad59e504253ccfded401828ca3dd9e9db625935fbc766` |
| `sft-math-nemotron-math-v2` | `u001.part0099.jsonl` | 300,019,832 | `14505d8b8f8cef4497496de693bf862c2e19f5caba98b386f7951ef62827499c` |
| `sft-math-nemotron-math-v2` | `u000.part0108.jsonl` | 300,016,260 | `03bfab65af24981b3712ddfc8a3b61ea910a34de41787ee6543d8016fffc2006` |
| `sft-math-nemotron-math-v2` | `u002.part0106.jsonl` | 300,030,777 | `955d5224e02f160cb37c38ad5101e35e3c47119b621144b1c78d14558ebf7005` |
| `sft-math-nemotron-math-v2` | `u001.part0100.jsonl` | 300,016,586 | `e51d7ebfceb85abe92884378be6c8fc28e746d1071ec2281eee0c03c931021a0` |
| `sft-math-nemotron-math-v2` | `u000.part0109.jsonl` | 300,041,989 | `662f614e9d8e409aeb6eb63bd8e1c3e0e039dbd14d5f4d26a70dd452fb8dd1ba` |
| `sft-math-nemotron-math-v2` | `u002.part0107.jsonl` | 300,009,536 | `02b17ebd756383d4f18a51cd632e9bdcd1e4760797899c8fc9867e5bb65761b9` |
| `sft-math-nemotron-math-v2` | `u001.part0101.jsonl` | 300,003,155 | `002deec13ef0efb318fec966c1fb30f20f016c3d3da2719e70ee188c910aaf24` |
| `sft-math-nemotron-math-v2` | `u000.part0110.jsonl` | 300,027,996 | `c3e8af16607f0b80ef00966bd161899597c00a2fe600c5f04e02f49d27446076` |
| `sft-math-nemotron-math-v2` | `u002.part0108.jsonl` | 300,014,060 | `7fcdc359fa2cb379beb7033a61f3e99d93864f5fc6d4c393863460f67af2550e` |
| `sft-math-nemotron-math-v2` | `u001.part0102.jsonl` | 300,009,201 | `7d2cbdd8ee2abab6e748b89e8c750c4bb569c44b321b4a1b9d0f872318fd3f7c` |
| `sft-math-nemotron-math-v2` | `u002.part0109.jsonl` | 300,015,829 | `3239c7b07cd76faa31d6e7be50cd8ac09203116a9eb0669979f9c10be7093cce` |
| `sft-math-nemotron-math-v2` | `u000.part0111.jsonl` | 300,022,240 | `a398f432ebdbe69f20c010446feb6cab451f5ac97d365cb701a8138957d307e4` |
| `sft-math-nemotron-math-v2` | `u001.part0103.jsonl` | 300,007,544 | `75047f91fc3313576ff6a27916053843032a8e43053247256bdee91c6990d5a6` |
| `sft-math-nemotron-math-v2` | `u000.part0112.jsonl` | 300,171,764 | `f40ffcc1082d060a9b5151888173ee4b8298accbd01fadc02fe5470632ba0495` |
| `sft-math-nemotron-math-v2` | `u002.part0110.jsonl` | 300,067,728 | `e9fd9eed00942d1403774235f322176a70ac9c6442cafe923d3e1dbca0e1ef16` |
| `sft-math-nemotron-math-v2` | `u001.part0104.jsonl` | 300,029,168 | `3085d06ff6af763b844eeb1610088507a4d65e591837b05bc5795dcff906e44b` |
| `sft-math-nemotron-math-v2` | `u002.part0111.jsonl` | 300,014,919 | `f77b4169d9d53b380f299b007303d8dc8570facf4665a3cc60324a76e38c92e2` |
| `sft-math-nemotron-math-v2` | `u000.part0113.jsonl` | 300,019,931 | `94d5ed3d81f5cbdb9ae889ddb7374961b1f3d34ec3760eb10d7a6acd8d39be6c` |
| `sft-math-nemotron-math-v2` | `u001.part0105.jsonl` | 300,035,773 | `843b93c75d55e1476bf31980c2a00015ca657c9427f28ba8cba3a723280a0afd` |
| `sft-math-nemotron-math-v2` | `u002.part0112.jsonl` | 300,062,728 | `284ed508f0cb0703f791bd2533d50661e3db882f160fbd23fd46b416513e94ad` |
| `sft-math-nemotron-math-v2` | `u000.part0114.jsonl` | 300,010,724 | `c87b5e6f10c93499ed1766aed468e9b674254a14ff944618cce7f8346b9baf95` |
| `sft-math-nemotron-math-v2` | `u001.part0106.jsonl` | 300,122,333 | `87d6285f95ecb64b07ecd5a4a7978b2e3082137e5da8ee03bd08c181d7f38c93` |
| `sft-math-nemotron-math-v2` | `u002.part0113.jsonl` | 300,005,214 | `7e8ac841031321c2adc17902bf9ed4096ac61c7019611efba8e4ba1517675ed0` |
| `sft-math-nemotron-math-v2` | `u000.part0115.jsonl` | 300,011,510 | `c00feb9828a42868c365ac0b59e5d5a8a8af326dbcbcce1acc4f62f6faa30a62` |
| `sft-math-nemotron-math-v2` | `u001.part0107.jsonl` | 300,004,039 | `62dda2e19ac79a33bc23c6c3c686158139492b4a11ab01f4c3e77b5ac838b8b9` |
| `sft-math-nemotron-math-v2` | `u002.part0114.jsonl` | 300,094,858 | `99185341951f777cab6c7941b8bc0cabe15d909a09d64001fefb0a5f69d3e57d` |
| `sft-math-nemotron-math-v2` | `u001.part0108.jsonl` | 300,026,853 | `8d7ee11178752bea43034765bf08dabe72fcc90c5f1549cf14e527b887284461` |
| `sft-math-nemotron-math-v2` | `u000.part0116.jsonl` | 300,009,468 | `d8f860c84e4c205ca295a877989f3dc14cdbc13743fb90b7c23dcfb9644a9f17` |
| `sft-math-nemotron-math-v2` | `u002.part0115.jsonl` | 300,041,451 | `06250494e3b95fe853666fdc614bb9eab204061c9754686ed8e409523873824d` |
| `sft-math-nemotron-math-v2` | `u001.part0109.jsonl` | 300,018,051 | `2395a53a59f06713b105848a4fc1124bf46e101256fe152dcecfc00e58650db6` |
| `sft-math-nemotron-math-v2` | `u000.part0117.jsonl` | 300,022,026 | `a86c998f0e7b22afc8c345b79afa9548bb3583ad3a2cbf63eb3c6039e17af1b0` |
| `sft-math-nemotron-math-v2` | `u002.part0116.jsonl` | 300,006,731 | `2cb23d97abcf1835988a5926e9abd706d3dfa23dd3d91aa28cd40a73e0ac1703` |
| `sft-math-nemotron-math-v2` | `u001.part0110.jsonl` | 300,079,080 | `ca6dcbb7e96f3f582fa060b0ea2621e2e7dff9f77af46a33a7042450a6100a6d` |
| `sft-math-nemotron-math-v2` | `u000.part0118.jsonl` | 300,040,890 | `3c9f9ccb4abcf855cf06b5a5bd4b97f026f47113eede6507aca435d535c3a6e1` |
| `sft-math-nemotron-math-v2` | `u002.part0117.jsonl` | 300,059,542 | `4e22753052f4283a5c52c39edc4127061b54ae0bd6d46433d167b7264b0d2f6f` |
| `sft-math-nemotron-math-v2` | `u001.part0111.jsonl` | 300,012,412 | `c9153ae2cbc012efeb7ad7cd368525fd83b66154773b4237b18d559d4fe64aa5` |
| `sft-math-nemotron-math-v2` | `u000.part0119.jsonl` | 300,078,748 | `4b51507e45e8e7b6cd02f2bdf3e9a76ccc6acaecb6f37b129ffcdc785cc93d3f` |
| `sft-math-nemotron-math-v2` | `u002.part0118.jsonl` | 300,001,894 | `959182ca1785b019189a4d6a951ae9b4a3602fb873b1036021febfaf1ab23a3e` |
| `sft-math-nemotron-math-v2` | `u000.part0120.jsonl` | 108,143,216 | `9615d7981cd13da11646872f246ff30b766622ddabc02bf2172a7fd15ea00607` |
| `sft-math-nemotron-math-v2` | `u001.part0112.jsonl` | 300,021,683 | `eac1b924ec0b159757509c02dd88d5264a06fb240a4be0250208c4d66da72408` |
| `sft-math-nemotron-math-v2` | `u002.part0119.jsonl` | 300,039,317 | `f3128eedaac072bb117d14d33125f067667c4965af9b9970cbda1c88b237b63b` |
| `sft-math-nemotron-math-v2` | `u002.part0120.jsonl` | 117,223,766 | `7840a1e478938d1d5d9903947d1a9b014a99d41ace4fff0b115301745e2dded2` |
| `sft-math-nemotron-math-v2` | `u001.part0113.jsonl` | 300,036,255 | `6f4cd32f780a968bfcb1acce6954177bfbf13329928b86fce3ba63eb5e524472` |
| `sft-math-nemotron-math-v2` | `u001.part0114.jsonl` | 300,015,473 | `6e91affaa795fd5ce744efcc44e78c7b4ffa517f8a105ad231bed803c6ca4bca` |
| `sft-math-nemotron-math-v2` | `u001.part0115.jsonl` | 300,022,724 | `9cc98d5d639eef7349c6446bd3fd35978764615360c6f9f813db8c1b9d30b2b4` |
| `sft-math-nemotron-math-v2` | `u001.part0116.jsonl` | 300,020,081 | `79a61e08553df8a3e337501fb32ab78c1362061b2d7af3d88ad1e9ad3a933530` |
| `sft-math-nemotron-math-v2` | `u001.part0117.jsonl` | 300,039,840 | `63a91ee1e37c91f8a97a99f30b3f2d46d3b28caee7f5a174df1de9d3e1a0d58e` |
| `sft-math-nemotron-math-v2` | `u001.part0118.jsonl` | 300,001,268 | `79cfbaf011f73a18b2845339756735e60c9c7ccef392f7074061234e0c89b3a4` |
| `sft-math-nemotron-math-v2` | `u001.part0119.jsonl` | 300,000,596 | `e95ecfe5de5588f5645dc4eeaf1e8c8fb2c05162a6172cfc66c03c8992bf4414` |
| `sft-math-nemotron-math-v2` | `u001.part0120.jsonl` | 122,754,221 | `5f9928c06aa86544ba660603650249489a9c9f3affbec28eb9fc78996a309c6f` |
| `sft-math-nemotron-proofs` | `u000.part0000.jsonl` | 300,005,219 | `dd82a8577038899c92d3405a4484730f70501a048a8e6570d4037b621eb4c153` |
| `sft-math-nemotron-proofs` | `u000.part0001.jsonl` | 300,009,979 | `d6e8ba94c6145adce57e621ded58e98cb07b5f539780f88c44753c67aa944b63` |
| `sft-math-nemotron-proofs` | `u000.part0002.jsonl` | 300,009,946 | `203fad8a8b543c38b4d364830b7ad0f3c1c52ebedd79703aac3fea79aed7dd52` |
| `sft-math-nemotron-proofs` | `u000.part0003.jsonl` | 300,010,549 | `0b96e07a8cf0cfe12fac6ee8cde4997d5d4e5140937f0e61fad6478449131282` |
| `sft-math-nemotron-proofs` | `u000.part0004.jsonl` | 300,120,836 | `5277139219bba84919c6d7266f47988b70968239f0c7852d581e98e0e61f6dad` |
| `sft-math-nemotron-proofs` | `u000.part0005.jsonl` | 300,012,963 | `618356941cd0d4ae24d5945b88392e269e22db75c3d0c5383fb35b44153a9f95` |
| `sft-math-nemotron-proofs` | `u000.part0006.jsonl` | 300,017,057 | `89d1504d95ad6c3f51a2127057e1ea4d3b912485854ca3302cd53d5a2e5270da` |
| `sft-math-nemotron-proofs` | `u000.part0007.jsonl` | 300,003,530 | `1ada410872c6a056f1d51f46a048e25957ebab681bea7136b0a0de25cdb65384` |
| `sft-math-nemotron-proofs` | `u000.part0008.jsonl` | 300,011,715 | `fdd329d10a53c3c06b4caef0cf8474232ffdbea60c34be261e288d5d22203e2f` |
| `sft-math-nemotron-proofs` | `u000.part0009.jsonl` | 300,002,554 | `f9473e435626fe5e4186f294203797f17c01efb2da0a560696e9f2907c0d2113` |
| `sft-math-nemotron-proofs` | `u000.part0010.jsonl` | 300,000,600 | `10e9a7ca34a9916739edc570385841f4cd28b0746ce686e66b22662aeb339ceb` |
| `sft-math-nemotron-proofs` | `u000.part0011.jsonl` | 300,036,178 | `d5998ce8ea906f5b4750afb69b557929a33f658cc13791cc967d175a4afae134` |
| `sft-math-nemotron-proofs` | `u000.part0012.jsonl` | 300,022,010 | `3c6198e2e635326a33175e3553820c4dcb6df75db6df6a4a578582c41aeff136` |
| `sft-math-nemotron-proofs` | `u000.part0013.jsonl` | 300,002,545 | `4abb1418c1d777d31bb4809371b9e307d547644836a9444aa8b077fb21efcb2f` |
| `sft-math-nemotron-proofs` | `u000.part0014.jsonl` | 300,016,112 | `b2b3128169626bf9c0bb4de7af87da95b4a471d75cf3182a375ffb7f106075f6` |
| `sft-math-nemotron-proofs` | `u000.part0015.jsonl` | 300,012,144 | `786e607c1be36f26385fa0a350e475ece509a8b379f795cb1fd6f1e3b85190b9` |
| `sft-math-nemotron-proofs` | `u000.part0016.jsonl` | 300,040,996 | `54a72a3921bd3125f08c0ec2a26d14ec891f5eeec3c19cb83a3b5b6c29ca67da` |
| `sft-math-nemotron-proofs` | `u000.part0017.jsonl` | 300,063,049 | `8896b14493d107c6342402ea3057ca1c6ccd1c28aa84834b0f60fc7d822c1fe7` |
| `sft-math-nemotron-proofs` | `u000.part0018.jsonl` | 300,012,886 | `de1546e37bf11d9e8330b1676544cffc6c33e0940237611d03409fc843ae921a` |
| `sft-math-nemotron-proofs` | `u000.part0019.jsonl` | 300,018,328 | `0830a0c5bc5ffc9bd780c9a0afd9af960325d7b9becb3cd2b5d87360c7d8a2bd` |
| `sft-math-nemotron-proofs` | `u000.part0020.jsonl` | 300,001,376 | `f2420fba75233d6e153344f2bdec3613f1a01892474e5a31c72a9768a6c94880` |
| `sft-math-nemotron-proofs` | `u000.part0021.jsonl` | 300,001,766 | `6532a476172993b5a75fa4924561a3873a0d6fd481ee003bd778a88c9940d369` |
| `sft-math-nemotron-proofs` | `u000.part0022.jsonl` | 300,010,669 | `6261c3650365f8134dd1bc5bd2e2d17d193512180b48f569ca39036500688058` |
| `sft-math-nemotron-proofs` | `u000.part0023.jsonl` | 300,044,398 | `c90823152008e21e8fa1c2e48430b0339f95865d68d358c60f14cdb916cb308b` |
| `sft-math-nemotron-proofs` | `u000.part0024.jsonl` | 300,041,129 | `b03cd8e99877cd30a3827835d3b801d6c349f6425759b07da4deb1fb4d85342f` |
| `sft-math-nemotron-proofs` | `u000.part0025.jsonl` | 300,020,936 | `e6a282d6e9d8d28ddbe86be481d19bc5e73b204c399506e4ac21b3d611266e42` |
| `sft-math-nemotron-proofs` | `u000.part0026.jsonl` | 300,055,880 | `82d7255a7103e2d139492b6f6a575f863f3b145834aabdcab48290631b815198` |
| `sft-math-nemotron-proofs` | `u000.part0027.jsonl` | 300,024,733 | `b1288eb1d73661f0cb8dcfd7feb6dab0e815f071f6d557d7be10717b57a55ab8` |
| `sft-math-nemotron-proofs` | `u000.part0028.jsonl` | 300,020,780 | `47030ad4894ae4e4015708cc41dafe89e1f3c1e87feb0397f47852758fe05b60` |
| `sft-math-nemotron-proofs` | `u000.part0029.jsonl` | 300,014,348 | `8dd91e78222f285d6b747ce4d3ac195f0f2483ef9c9565bdbafd204a805a7fff` |
| `sft-math-nemotron-proofs` | `u000.part0030.jsonl` | 300,024,010 | `38ba5fee96f9b54347c4a0ea64a6a9e9b6be7a9e3327a70b978d7c2b07c7bf7d` |
| `sft-math-nemotron-proofs` | `u000.part0031.jsonl` | 300,027,580 | `e72895ef27183fc16bc053474e0088ef4b76ce370c4cff6f8043db54670b498c` |
| `sft-math-nemotron-proofs` | `u000.part0032.jsonl` | 300,018,732 | `a39900896bd2b7397f46d6abb8fcd146d2128a5c221f2722f3b7f9e6eb235dfd` |
| `sft-math-nemotron-proofs` | `u000.part0033.jsonl` | 300,009,344 | `168b8757cd02adeaefc4f567e2505031ba028f3352bc33d1390b902e0a21082b` |
| `sft-math-nemotron-proofs` | `u000.part0034.jsonl` | 300,030,400 | `0cc634baa66abcfe8eae20d1082d3136ffe685e116244d5d4c117d84d5798920` |
| `sft-math-nemotron-proofs` | `u000.part0035.jsonl` | 300,039,573 | `90c5c6575a293cacd2372de4b6c825f726b9048d6e78d525e200879b66a0de15` |
| `sft-math-nemotron-proofs` | `u000.part0036.jsonl` | 300,044,585 | `843163aaedc1ad09247942f2579cee34044fe66bea20d81038a6315a15a1085c` |
| `sft-math-nemotron-proofs` | `u000.part0037.jsonl` | 300,040,605 | `6baccb2df101c3b9447933cb902448ebcf7186fd0a14a95dfa83aa6692811445` |
| `sft-math-nemotron-proofs` | `u000.part0038.jsonl` | 300,028,145 | `dc1e9666720f4f93ff90fbce4e4210d68ca86471f7f64f5dcd6f21ec73f3b9bb` |
| `sft-math-nemotron-proofs` | `u000.part0039.jsonl` | 300,011,598 | `2a51cc6a748b90a8dd988bf3d1085700ccea7baba88a1163c7fb31b0177e1139` |
| `sft-math-nemotron-proofs` | `u000.part0040.jsonl` | 300,007,556 | `34c3450ad1f415cbda4d65abd71d7ddd1c535d6715afc9d43a166682ed470797` |
| `sft-math-nemotron-proofs` | `u000.part0041.jsonl` | 300,000,146 | `90d418b07b620d6c26aec305de65c12a5ec5ed58ac24ebb33eb7f233304e84aa` |
| `sft-math-nemotron-proofs` | `u000.part0042.jsonl` | 300,016,770 | `66bdf7a8416a00b7157e4dba145a6813ad904396dc42497c15caa82ff8eddd11` |
| `sft-math-nemotron-proofs` | `u000.part0043.jsonl` | 300,020,604 | `3f2e6c97005340c729c498b9a910f49ac0c9f909528d14390d5727985bb3372d` |
| `sft-math-nemotron-proofs` | `u000.part0044.jsonl` | 300,003,887 | `35a5c6ff036f136eebcc1f3aaee0efe3c45090e7d96b92d30740a5c04050bb95` |
| `sft-math-nemotron-proofs` | `u000.part0045.jsonl` | 300,013,341 | `bd05908b29ed55c42fd9a6b54dff812550a006f64c8249855dcbccfa23d4223c` |
| `sft-math-nemotron-proofs` | `u000.part0046.jsonl` | 300,072,765 | `8fd98c11a43e2bb3f28f4152c2165d1508723629d7e8c9b4d647777f348f884e` |
| `sft-math-nemotron-proofs` | `u000.part0047.jsonl` | 300,029,714 | `cafba32aec0b6bd781c63f11fb028fc740dcff887aef97429032d124867e65c6` |
| `sft-math-nemotron-proofs` | `u000.part0048.jsonl` | 300,000,280 | `4b69abd290e762a29f1b56c8c0b89f3930b285e303bd55073fa7d90281d95270` |
| `sft-math-nemotron-proofs` | `u000.part0049.jsonl` | 300,025,566 | `be90ba40ef0fd96bcb08a92f54a4e845098c10c2193f56787c0ed20b2e0cea83` |
| `sft-math-nemotron-proofs` | `u000.part0050.jsonl` | 300,005,312 | `c10656a2e7d28d5135effd8bb5113851a9379c37bcde73692681e2e66f6a9bb2` |
| `sft-math-nemotron-proofs` | `u000.part0051.jsonl` | 300,031,636 | `b1d4d713438139e7533e1c4eec975d52b90a49dabe5b3d5c0e633c20aeee20a1` |
| `sft-math-nemotron-proofs` | `u000.part0052.jsonl` | 300,014,132 | `72cc65a3c22b515551a71c4c019cff99baa53fe8cd60e79ff69e8a2e62d25884` |
| `sft-math-nemotron-proofs` | `u000.part0053.jsonl` | 300,002,027 | `10eeb56986d7bddada86a49f88171db088ad1dead51d118a4b74928ef46264c9` |
| `sft-math-nemotron-proofs` | `u000.part0054.jsonl` | 300,018,591 | `f6fe82170925e5299a019f7dbaf22fc8825895a983f4b2f2cb543ec244afcf66` |
| `sft-math-nemotron-proofs` | `u000.part0055.jsonl` | 300,012,059 | `2758ea73eec1832c30b66f406901a435249b507adddc3651d0bbe9beafeb6d01` |
| `sft-math-nemotron-proofs` | `u000.part0056.jsonl` | 300,044,175 | `ebe5667592be869153cd86d457e8dc2e70b214c14a5fbc1e0461a303460b0fa6` |
| `sft-math-nemotron-proofs` | `u000.part0057.jsonl` | 300,001,915 | `6766634e7776677aa10e43fa97b57c27b3b77e5e3bcd09f326117a0b7245bce2` |
| `sft-math-nemotron-proofs` | `u000.part0058.jsonl` | 300,024,031 | `ec6a8f42acac30e927dbdf7c6bc6c37b38315e0aa095098ad60a9688387fe564` |
| `sft-math-nemotron-proofs` | `u000.part0059.jsonl` | 300,008,984 | `fe257b57db7730f8c3777b2daf1a248db7e45adc2551c0616485d3753c60b527` |
| `sft-math-nemotron-proofs` | `u000.part0060.jsonl` | 300,023,851 | `1d5884763ff817a1af18b0b2a39ebd6b7b89fdd337105e988587dc2cf6b8bdde` |
| `sft-math-nemotron-proofs` | `u000.part0061.jsonl` | 300,060,921 | `db2c92ee6cec7e3002ec7ae93d8a24943cdd49007412eca147d9c7ba4e5e3fd9` |
| `sft-math-nemotron-proofs` | `u000.part0062.jsonl` | 300,021,454 | `81b2a850fdc5c058d512ace49ce688c1a1a658e9780fe7a6ca0a472b7dfed153` |
| `sft-math-nemotron-proofs` | `u000.part0063.jsonl` | 300,003,326 | `7d422174e279fb812afa980329d242ecb420efb5181354e9b2b804d6bdf8ab19` |
| `sft-math-nemotron-proofs` | `u000.part0064.jsonl` | 300,029,490 | `b77dfb3ccb5ed9f20e98665cb9e964fbe92ea2688bf17138725f3c5189e90c00` |
| `sft-math-nemotron-proofs` | `u000.part0065.jsonl` | 300,007,872 | `f6ac5a91dd8ad945ba9884f9d19ad2037277f51707aae8ff2feebad772e5e6a5` |
| `sft-math-nemotron-proofs` | `u000.part0066.jsonl` | 300,021,197 | `b4cef45b0dc98c81a7ee664df4aa06fd7d1cd75b5068e63bfd38d7552d397fc8` |
| `sft-math-nemotron-proofs` | `u000.part0067.jsonl` | 300,001,520 | `095e63af901e5c7ff75a8cb836d83307ec789a9d207433aff855af82361341b2` |
| `sft-math-nemotron-proofs` | `u000.part0068.jsonl` | 300,018,909 | `6a056e819c7207f2bc4f3aa459ac6255e8992c7b81b38690e7bcb05b7ef3f606` |
| `sft-math-nemotron-proofs` | `u000.part0069.jsonl` | 300,052,890 | `47be19e92f164647ad674304011e2752064937fc8631b98515984793dbbaf2b2` |
| `sft-math-nemotron-proofs` | `u000.part0070.jsonl` | 300,042,712 | `c8ffb28ebb7a840b850a9c57e4dfca88e2e0e914ac5eead82d735b0d5de7c3c3` |
| `sft-math-nemotron-proofs` | `u000.part0071.jsonl` | 300,007,645 | `bddb0af78573f67ae89ac5d0ee1a498a5a34d5834c1a48c42e7df987ab047454` |
| `sft-math-nemotron-proofs` | `u000.part0072.jsonl` | 300,100,009 | `51397a1e8337346ddaa41b0327dffffbb74f42b543e7783ab6a7409774098c0c` |
| `sft-math-nemotron-proofs` | `u000.part0073.jsonl` | 300,013,747 | `1532c85b4ccf4dcba2bfb2af008cf6d217a9ca64645caef7f260ec35b9348949` |
| `sft-math-nemotron-proofs` | `u000.part0074.jsonl` | 300,022,620 | `60cc1a95465a75440fa95b5ba0a0db03e64728ce0bc2b012616b123b5af878ff` |
| `sft-math-nemotron-proofs` | `u000.part0075.jsonl` | 300,004,591 | `fb9e5b1ace3b378e4935442205ce83c951bb3d5afd7c4df6dcd590a8c601124a` |
| `sft-math-nemotron-proofs` | `u000.part0076.jsonl` | 300,079,749 | `73ca4ec38b04a72b5aaabafb17dcd34b718054458143fee1cb9121a1dbb5e119` |
| `sft-math-nemotron-proofs` | `u000.part0077.jsonl` | 300,046,249 | `b795ed1adba930931cc17718028872648844b8fcab2ad3f887e9b07871e73b20` |
| `sft-math-nemotron-proofs` | `u000.part0078.jsonl` | 300,041,304 | `d364b7d85d0688ea790cd6c66d80c93c9e1050772e67679210a5a2890a68aa11` |
| `sft-math-nemotron-proofs` | `u000.part0079.jsonl` | 300,034,278 | `66243e53df46d9ba2fba4bb616ff87b525dedeb889b8741c191c51c44ad8376e` |
| `sft-math-nemotron-proofs` | `u000.part0080.jsonl` | 300,002,384 | `616b1740601edab2bbc4271258acba7fff7f453ddd7d2259824fa64318f60b27` |
| `sft-math-nemotron-proofs` | `u000.part0081.jsonl` | 300,007,129 | `c3b15745a87af14e93a6e7eb34343b42a60e595f662c29685ded731c50843b13` |
| `sft-math-nemotron-proofs` | `u000.part0082.jsonl` | 300,004,292 | `a9c77105a4ed183daf1ea065b920dc3227424f4f62119486c1e86eee92b5992e` |
| `sft-math-nemotron-proofs` | `u000.part0083.jsonl` | 300,009,362 | `31f0d03c1cf932fa24142c321c979f0a1125510735d0c9d013be41656d9f0365` |
| `sft-math-nemotron-proofs` | `u000.part0084.jsonl` | 300,064,517 | `289fcc991031718915f01f8dbbdeabf63ef7c862ec942438b7b92e7c522829ef` |
| `sft-math-nemotron-proofs` | `u000.part0085.jsonl` | 300,029,926 | `4bdf9769cde37dc4a6ec9d44f2bfaf51a7ab2e23159a09ef208ada21961ad3a2` |
| `sft-math-nemotron-proofs` | `u000.part0086.jsonl` | 300,017,398 | `1a129defd9261b37820e6f49a2fff430d798d7e8a34c3fd677f2a94345f35313` |
| `sft-math-nemotron-proofs` | `u000.part0087.jsonl` | 300,046,386 | `b58f7f5873810f2dd9b1e8656ab615a7b04d1f3b274d1daa002b902c28ec02f6` |
| `sft-math-nemotron-proofs` | `u000.part0088.jsonl` | 300,018,558 | `73ce1a44e81d2f9cab5ece74a9c7dc018c0fbeafb46e29b848fe86c7f2fa5a08` |
| `sft-math-nemotron-proofs` | `u000.part0089.jsonl` | 300,009,473 | `afb0f634cd812fd330f40fe4fadc56752904f89dcbb1f60f23011d902f6cae65` |
| `sft-math-nemotron-proofs` | `u000.part0090.jsonl` | 300,001,960 | `4d1ad49ee6c5fc3ba424e282c9099a359f7074cbd2cda0dc1da8b03462016266` |
| `sft-math-nemotron-proofs` | `u000.part0091.jsonl` | 300,012,627 | `f12dfb4582c1da92c19a9e3362b607128efddfd2d116a98797c470b416880177` |
| `sft-math-nemotron-proofs` | `u000.part0092.jsonl` | 300,035,878 | `76bdff3228b3ed1b9e75fbff1611fdb58a04e2e4bad9eeba1d869f8ff7e5c66f` |
| `sft-math-nemotron-proofs` | `u000.part0093.jsonl` | 300,034,553 | `5721cdbc1b6bf98a8c6a07b1301752d59d2a643a66efdb693049551614c9ba89` |
| `sft-math-nemotron-proofs` | `u000.part0094.jsonl` | 16,191,897 | `22d47379c3348ff3e693b4948a88125f26a2c998d4db72569b6958aa1940e05b` |
| `sft-math-nemotron-sft-math-v4` | `u002.part0000.jsonl` | 300,033,713 | `ff6d35799647cf7d2eb426d39c073da6847d9d33ea42e2fbedd6d06bdad87461` |
| `sft-math-nemotron-sft-math-v4` | `u000.part0000.jsonl` | 300,003,632 | `dde1c7abcb1f385c3f798d689f513eeeb3435f57d7f295771f2b506ca30c40d7` |
| `sft-math-nemotron-sft-math-v4` | `u001.part0000.jsonl` | 300,179,263 | `210b4386521e9743742a749af6e0a9d908968ecc89f9398d924ffa9454bcd9d7` |
| `sft-math-nemotron-sft-math-v4` | `u002.part0001.jsonl` | 300,002,848 | `b4390c488db1ca8b8b5e2a5249cc2d715f4b7c9d24421acbde1b41c589c00f5f` |
| `sft-math-nemotron-sft-math-v4` | `u005.part0000.jsonl` | 300,052,479 | `12e280fafa8e4b4d2d66193668714273d28fed76a2a77d089c739212cb9a3e38` |
| `sft-math-nemotron-sft-math-v4` | `u000.part0001.jsonl` | 300,017,403 | `06b2c15fb16d5764ef81b4b8f9b25fa161513160dac416cd2e5a5721b9f93211` |
| `sft-math-nemotron-sft-math-v4` | `u007.part0000.jsonl` | 300,044,592 | `f07032454396df1bf139aec44af08aa55d8c8c3d7b1452228c16a4817a6bd546` |
| `sft-math-nemotron-sft-math-v4` | `u001.part0001.jsonl` | 300,116,295 | `bfe6a5804c1864de24f9fef7765f6a0039655139c9d7b1ee4c5f47252745234e` |
| `sft-math-nemotron-sft-math-v4` | `u002.part0002.jsonl` | 300,069,657 | `0faa2bb14e756f41064ef7948edf322a7957531cfda24e39461d92692b2c6490` |
| `sft-math-nemotron-sft-math-v4` | `u003.part0000.jsonl` | 300,016,793 | `702522c2a173a7d2fdc927bd1b899fd0e7db3bbfe98494f5000dd5dbc44dfe2a` |
| `sft-math-nemotron-sft-math-v4` | `u005.part0001.jsonl` | 300,196,066 | `eaa7ffa5799d3c89f917ce13da3393a266518af36b48135e2c917a7f2d523433` |
| `sft-math-nemotron-sft-math-v4` | `u006.part0000.jsonl` | 300,077,311 | `8e074750d19dd236437b83aee154b58260be84979e10300b1679f66519b0dba0` |
| `sft-math-nemotron-sft-math-v4` | `u000.part0002.jsonl` | 300,001,235 | `d321d2794a371cff9d33be5e6e620828c0549942326c36760e4fd082c86e0685` |
| `sft-math-nemotron-sft-math-v4` | `u007.part0001.jsonl` | 300,144,379 | `b8e52d1833b5b23ec81021bfb1440819e27c8bbee5329274d4f209fa0f4c9432` |
| `sft-math-nemotron-sft-math-v4` | `u004.part0000.jsonl` | 300,027,581 | `49d67e3c980bc1273f0cc1940d28478bf79b53cbc5bf98daacdae068ff0ae89f` |
| `sft-math-nemotron-sft-math-v4` | `u001.part0002.jsonl` | 300,186,861 | `8de9381facb21af773434a3300474adda762904d92e16e3c7bca7b20be61bd1f` |
| `sft-math-nemotron-sft-math-v4` | `u002.part0003.jsonl` | 300,009,108 | `f4e9d81635639484a6bf20735fe22ab6f9eb8ccf54abf3a8e965bac03932c594` |
| `sft-math-nemotron-sft-math-v4` | `u003.part0001.jsonl` | 300,052,294 | `2472d609bec5d7e0ed13b9bfdf05f1b775a89527699a7ae7b242a81a9e6bf502` |
| `sft-math-nemotron-sft-math-v4` | `u005.part0002.jsonl` | 300,121,853 | `054c383a3b7e2df9097216a771e9a7d5ca7ea29700fa92592c17570db83cca50` |
| `sft-math-nemotron-sft-math-v4` | `u006.part0001.jsonl` | 300,046,937 | `71fd766b0c3c9593b7349168f798ec3d6b7d537fbd62b34c825195529a67884d` |
| `sft-math-nemotron-sft-math-v4` | `u007.part0002.jsonl` | 300,182,478 | `47de771f839112611b2f64c95332ba755dd52d8f8c53b50ceb998798990404d0` |
| `sft-math-nemotron-sft-math-v4` | `u000.part0003.jsonl` | 300,083,700 | `a25631fee35939522d881605021ad275f4970b10cef839805aabcf4cb37e13c5` |
| `sft-math-nemotron-sft-math-v4` | `u004.part0001.jsonl` | 300,059,436 | `75fee2b47baf12e0de637e8b6aab531cf669c5d175ced74b8692d6c61c6ab524` |
| `sft-math-nemotron-sft-math-v4` | `u002.part0004.jsonl` | 300,011,194 | `56990867b3bf8d035df637f592b249ec25326dcf3f8c8c86fca55b83cdbc485a` |
| `sft-math-nemotron-sft-math-v4` | `u001.part0003.jsonl` | 300,101,449 | `9e91fbbdc0b0f6a7a6e0b8e3f0a80532ad19348a322286bf4f0b7f98083d279d` |
| `sft-math-nemotron-sft-math-v4` | `u002.part0005.jsonl` | 13,432,056 | `9dad5806bb13b64920c0e817157c0760f4803619a7648f828a9dde15ae08b919` |
| `sft-math-nemotron-sft-math-v4` | `u003.part0002.jsonl` | 300,028,955 | `541756f6f4020c718dda789f2856088ce1ff2cba02b67ede921ce46e99e3a561` |
| `sft-math-nemotron-sft-math-v4` | `u005.part0003.jsonl` | 300,041,703 | `5e7ec606b1679c4760b13bb9c0a241138c0ecd5f9f28db305237cd1c0efa2ac6` |
| `sft-math-nemotron-sft-math-v4` | `u006.part0002.jsonl` | 300,013,761 | `aebd639b3f619a6821bff50fd87e76c181d6558b65e494a1bf521f85912053ec` |
| `sft-math-nemotron-sft-math-v4` | `u000.part0004.jsonl` | 258,397,188 | `99c6f85db822eced11ec196e14104183a6313c1d36542696fad3149651a930ac` |
| `sft-math-nemotron-sft-math-v4` | `u007.part0003.jsonl` | 300,036,562 | `60fbd3b790b2e3dedfab583b78731e580097f0df53176f5c7933958fff05e5ca` |
| `sft-math-nemotron-sft-math-v4` | `u004.part0002.jsonl` | 300,044,443 | `281b0af3fac736fb2d123301c9c823e97086cb4f7537fd5eee4aaff8133113fe` |
| `sft-math-nemotron-sft-math-v4` | `u001.part0004.jsonl` | 271,434,110 | `579bc764649ebb76390653b1fa0879878d68f4e3ea898c67709fd2a86e8af62b` |
| `sft-math-nemotron-sft-math-v4` | `u003.part0003.jsonl` | 300,155,480 | `1e7b73fa97c658d0841f0becf8d6866314b301173ddeef33b4862fe11fad8d9e` |
| `sft-math-nemotron-sft-math-v4` | `u008.part0000.jsonl` | 300,000,037 | `5550c81536731cba941ae564c7f96341bb0f8bc222e77b02efb3d31bca12f73c` |
| `sft-math-nemotron-sft-math-v4` | `u005.part0004.jsonl` | 300,002,358 | `962518ae2227115244843b193710ac307f43ca77f5b14125a4e7af6ef29595ae` |
| `sft-math-nemotron-sft-math-v4` | `u005.part0005.jsonl` | 9,378,558 | `f3a857a7a2bc012564a3cde1324a630294e2295c7f0c8efd91d7ab08ab77b2eb` |
| `sft-math-nemotron-sft-math-v4` | `u006.part0003.jsonl` | 300,002,920 | `5bdadbec7f8445f7e594aebbf2e2a040ce01e3cfb8937f0ae1f247fb007e985a` |
| `sft-math-nemotron-sft-math-v4` | `u010.part0000.jsonl` | 300,014,466 | `222c9659fd0b856f14beae95276825da2c57f86330596d6d1a6c2c76419ba6dc` |
| `sft-math-nemotron-sft-math-v4` | `u007.part0004.jsonl` | 300,048,597 | `7d1cabb1662faf379ac6be0a6278fa16b1bdbae67ec72d28865c6cea0a6fb127` |
| `sft-math-nemotron-sft-math-v4` | `u007.part0005.jsonl` | 63,118,023 | `357397541773d3eb817052ca62d29a65ac420dfaa2b8ec75eca7063fb8a47ffb` |
| `sft-math-nemotron-sft-math-v4` | `u004.part0003.jsonl` | 300,094,420 | `b3001706c0179f9033a306f7de4bd5411d639815bd1a6c6579ae659cda4296a9` |
| `sft-math-nemotron-sft-math-v4` | `u009.part0000.jsonl` | 300,005,746 | `59918140fed635fa7490c46b74794829225dc0a5e3012224bce94d191cd28789` |
| `sft-math-nemotron-sft-math-v4` | `u003.part0004.jsonl` | 300,001,318 | `8eda7e0b4a35cd634716bf68d5528d974bd30642a0625547a424c06075b5e6a4` |
| `sft-math-nemotron-sft-math-v4` | `u003.part0005.jsonl` | 13,049,287 | `d49bf71124834643dbd58688139ff914fc7aac3eb87be29b3ee95af770d07513` |
| `sft-math-nemotron-sft-math-v4` | `u008.part0001.jsonl` | 300,112,950 | `6e705bebc806b7cd494fc7412b83751ddfef29d5a16c439065e8fee049c7d28d` |
| `sft-math-nemotron-sft-math-v4` | `u011.part0000.jsonl` | 300,058,302 | `ad370ad3aae3c4f84da95d7d65a13a683d3b60e65f8f5895c10f10b74eea7def` |
| `sft-math-nemotron-sft-math-v4` | `u006.part0004.jsonl` | 300,067,644 | `17948fb1dbb86570f400b19a529f43aabac49f272d3b0eaf45b0cefddaa4b7d9` |
| `sft-math-nemotron-sft-math-v4` | `u010.part0001.jsonl` | 300,025,129 | `d706c33cc735e12a2053271d43b2bbf4e5d09cf916f2eefab9b4310aa2046a27` |
| `sft-math-nemotron-sft-math-v4` | `u006.part0005.jsonl` | 25,823,828 | `019f99f559272e786c524997add23bfeedc61886dee7b3329d19ce432430c650` |
| `sft-math-nemotron-sft-math-v4` | `u004.part0004.jsonl` | 300,247,162 | `a1e1414ed8dd986010bfe6f76c1f826f4a3ce9a89999511c17ba2712e7538c12` |
| `sft-math-nemotron-sft-math-v4` | `u004.part0005.jsonl` | 6,697,879 | `aa046d969b6f21b3e45c77d3ae0d8967b31bb9be84b5b16b9f85f2a1d68765a5` |
| `sft-math-nemotron-sft-math-v4` | `u009.part0001.jsonl` | 300,008,256 | `bc01d347e55b152c1a0963e32a29f3bb2eb0d2b67e2647f0addcbd78e51ff028` |
| `sft-math-nemotron-sft-math-v4` | `u008.part0002.jsonl` | 300,024,682 | `6b295383b803e3764c0bae9df669adc0be7b2cb3b364ba36b6654a6149043f15` |
| `sft-math-nemotron-sft-math-v4` | `u011.part0001.jsonl` | 300,005,368 | `52650c64629e7f160a77157119affdcf73f76f25accaf517c89f3bc47f2473ed` |
| `sft-math-nemotron-sft-math-v4` | `u010.part0002.jsonl` | 300,038,222 | `a3d217f2a6dfda4b3a30ff450e647e960bf47f4a0e0ec6f698fb761d2c27a16d` |
| `sft-math-nemotron-sft-math-v4` | `u009.part0002.jsonl` | 300,069,313 | `087c7a948cdc7f23f01980d2436f85f32dadf822ff9cf47f5cd572d57640b776` |
| `sft-math-nemotron-sft-math-v4` | `u008.part0003.jsonl` | 300,065,897 | `773eb8c4f772f4b44ff2b59b4bf2af0d57111b90d31623d27e565bfb30095b82` |
| `sft-math-nemotron-sft-math-v4` | `u011.part0002.jsonl` | 300,006,599 | `5f42289fbc44cd08de1bb371b33b6d96b1616f8f79c76773830e97cac6eaeea8` |
| `sft-math-nemotron-sft-math-v4` | `u010.part0003.jsonl` | 300,001,141 | `770bc4191998a7026fd5dddfb97274cf04d1f57303608a502b6ed34da9c9cfa9` |
| `sft-math-nemotron-sft-math-v4` | `u009.part0003.jsonl` | 300,043,201 | `69971dd0302aeb765d8f5be25bce0dc947173ca27535ca6f223af4b316550f9c` |
| `sft-math-nemotron-sft-math-v4` | `u008.part0004.jsonl` | 300,001,595 | `fc12e7d30e54c656ee87ca755f23c30329b26134a20513424cf0edf548ecfe04` |
| `sft-math-nemotron-sft-math-v4` | `u011.part0003.jsonl` | 300,004,644 | `030be17e924321ce8e3e085cd2095809e1f149052471ed21fdd48278bd00daec` |
| `sft-math-nemotron-sft-math-v4` | `u010.part0004.jsonl` | 300,002,375 | `21dc20a76d1371b5c59a82f17e5db92dcc013d035bf7ac935d90e17a16dc48cc` |
| `sft-math-nemotron-sft-math-v4` | `u008.part0005.jsonl` | 113,703,374 | `7c975523b0080da9f8f5694d6db6c0369cd2c1cd781746e937722b6441b6e856` |
| `sft-math-nemotron-sft-math-v4` | `u010.part0005.jsonl` | 112,978,241 | `24e8d2b9c987c29f11a91193575ff2fa6015a34246241cd3a6cc5087a440e451` |
| `sft-math-nemotron-sft-math-v4` | `u009.part0004.jsonl` | 300,040,016 | `b48c6f9c18fc89d19286f350003f7b3c79c0313077ffe2341308ca82a961fa11` |
| `sft-math-nemotron-sft-math-v4` | `u011.part0004.jsonl` | 300,042,395 | `a1ebb93575c4bf3720c47d5d31b200b3f818986bc55ec302f03b83937ecb14ca` |
| `sft-math-nemotron-sft-math-v4` | `u009.part0005.jsonl` | 112,373,892 | `72196d8755e5ea7ddbe00b8e532cee7ed854a9ba7d8883e6b4bf4276a3cb7ca7` |
| `sft-math-nemotron-sft-math-v4` | `u011.part0005.jsonl` | 114,354,137 | `008357cf750b5b7a205a748334de0cb7fa1a2883a461504cde9b0429e7c978d1` |
| `sft-math-openr1-math-raw` | `u004.part0000.jsonl` | 216,225,538 | `4eeb90bf2125abfeb8763c37bdd1e831c3be99bf4e72be5c0adfa7d515eeb3a5` |
| `sft-math-openr1-math-raw` | `u000.part0000.jsonl` | 161,568,374 | `8e894ba334c09fe84918734bd0cf6fbfc87888d6f67a75b273c932e1a1db95f1` |
| `sft-math-openr1-math-raw` | `u014.part0000.jsonl` | 153,109,040 | `5142d9937a1e9b56c5a4ff6bd55ab9cfb31371e3fa39822aef7cc64e97227bf8` |
| `sft-math-openr1-math-raw` | `u037.part0000.jsonl` | 205,664,650 | `c7623087db9c93f158652524df9984ec0c04ef384a2aec769196b92c34abda0d` |
| `sft-math-openr1-math-raw` | `u001.part0000.jsonl` | 191,071,566 | `8a700ec24c0f77b233dc147dcc546d1b6e7f56502800876df939057bcf3a2660` |
| `sft-math-openr1-math-raw` | `u015.part0000.jsonl` | 139,367,185 | `883270780f6d8ee8043d94d7ea541049907d1be1e2819bc14815f75b395e9be8` |
| `sft-math-openr1-math-raw` | `u010.part0000.jsonl` | 191,599,196 | `00fcda8fa32d14d3619497838b3adefd2eea0ae062f3bc0f04e7ee1fcf4e0baf` |
| `sft-math-openr1-math-raw` | `u036.part0000.jsonl` | 173,315,941 | `5f9ae7b44668acaf5db7c2f6629e41a171f8f3da07ca853045acc06cdc74e3b6` |
| `sft-math-openr1-math-raw` | `u007.part0000.jsonl` | 175,084,873 | `55e9afdb86329add1a26ad7ca883e106859573a6db017485d492f57eb6d439f1` |
| `sft-math-openr1-math-raw` | `u008.part0000.jsonl` | 175,007,047 | `fe0322d2758432fcbe8b35beb2c7715e81bf0ac866ad2d5d6afac5bc2ee561f0` |
| `sft-math-openr1-math-raw` | `u009.part0000.jsonl` | 176,360,843 | `48bbaa5f0d931b6ae28984ea2caed0686277cb7c0712565732eece8478ca0c20` |
| `sft-math-openr1-math-raw` | `u011.part0000.jsonl` | 181,672,218 | `918ee6690df8627ef25b2c1af3c1f9b489d8773161be1291a526b9012259997e` |
| `sft-math-openr1-math-raw` | `u012.part0000.jsonl` | 169,167,879 | `54879ad511581f4742f57a2cf326d609646430e12ebfa0de9eaac13d77ac9687` |
| `sft-math-openr1-math-raw` | `u006.part0000.jsonl` | 176,498,511 | `2c685fe8ffffd2254e6e42c864d6aab9184577ef0a0c4740f5045775e74eab17` |
| `sft-math-openr1-math-raw` | `u005.part0000.jsonl` | 186,596,566 | `71e695b88dbc0fb20180ac6f70695f90a56bfdb7130f7f404651e04f511f2111` |
| `sft-math-openr1-math-raw` | `u038.part0000.jsonl` | 176,530,662 | `1518c7b44a6204224458fb44cd1ac0f3a9569ba37f95c2cce66ceceb337e1167` |
| `sft-math-openr1-math-raw` | `u003.part0000.jsonl` | 133,922,001 | `b094db753df34d02724c55141347b7b2659a2ea69ac38b1db4efc8a4d65e2a9e` |
| `sft-math-openr1-math-raw` | `u002.part0000.jsonl` | 136,062,553 | `7a8d932f5f6c0105ef7dcb8757d695d96c178f1911874531271e26cbfd997f11` |
| `sft-math-openr1-math-raw` | `u013.part0000.jsonl` | 126,565,212 | `c295bb8bd0701e7587d776ff0da43bf89ad5654b5c3154ffadd078d4f3304966` |
| `sft-math-openr1-math-raw` | `u035.part0000.jsonl` | 93,354,791 | `350cc1c4627eca3d332b36020a398ef7a8797790f2a069a1d29eccc832bd077b` |
| `sft-math-openr1-math-raw` | `u034.part0000.jsonl` | 86,667,240 | `13dcd91768442c86a85a723a6530a1abe0225f49f3274baa99938d47ee6a5d65` |
| `sft-math-openr1-math-raw` | `u020.part0000.jsonl` | 87,570,519 | `9d4d6751cf6cb9d600f7d9d359bf5d38404e647ff80725c53e0d1b6bdc1c634c` |
| `sft-math-openr1-math-raw` | `u016.part0000.jsonl` | 87,123,528 | `0e94e60a1e7e6e94a526678d4dbfba016ce4c98de95672d504650cc0e2e2e92e` |
| `sft-math-openr1-math-raw` | `u030.part0000.jsonl` | 86,479,177 | `6f3bb4f726b989f81159932e523bf4679b8596f396ce1dff205388852efa9948` |
| `sft-math-openr1-math-raw` | `u033.part0000.jsonl` | 87,573,827 | `60440dd8497ae249a86086606ab533c3b55c505ebd7baf593481ab0971ca994f` |
| `sft-math-openr1-math-raw` | `u019.part0000.jsonl` | 87,560,526 | `e3165eb8a6c55d954d1f0a74dbe4ddb015bea68dd0ba2d8580003bfaa0f4560a` |
| `sft-math-openr1-math-raw` | `u031.part0000.jsonl` | 86,440,695 | `a217a48c0aed40c86b74e31f700b7a46177c65248c858d78b5c64d9f2d44c787` |
| `sft-math-openr1-math-raw` | `u028.part0000.jsonl` | 87,688,375 | `ca4a09a62df36154d434c9eee6ed5d247733f739ffed7aff89c615676eb2999d` |
| `sft-math-openr1-math-raw` | `u023.part0000.jsonl` | 86,946,828 | `9dc1ef2c7bff9318fb0f12651554349dea344bef9dd751cbe0f573604d7b94fa` |
| `sft-math-openr1-math-raw` | `u032.part0000.jsonl` | 87,645,776 | `a87dc26f789bbbfefb064794ea6369b72dda2300426f665242a1e93761ec5b4e` |
| `sft-math-openr1-math-raw` | `u024.part0000.jsonl` | 87,671,860 | `3ac26b196465429712ea99a6dd6f1ef5d1f65b709855424d6bdf218676999f3d` |
| `sft-math-openr1-math-raw` | `u018.part0000.jsonl` | 85,940,673 | `e1d2720651a6cfd8dc320cd74a063419f09419dfa813767e8d28d2ff1fa5d639` |
| `sft-math-openr1-math-raw` | `u026.part0000.jsonl` | 85,550,762 | `065843dacc68e5de048ae714a790c3d407410329896ca1584328a84204d4783d` |
| `sft-math-openr1-math-raw` | `u025.part0000.jsonl` | 87,044,489 | `dc0814e36f40bdc0ce8f6ff23f177a8c917dfc60406881a3c4d1ff0dafdf00e4` |
| `sft-math-openr1-math-raw` | `u022.part0000.jsonl` | 86,346,272 | `ed8d796f709d795387af5c027a5882f39b0b190b5d32ded489c5cf9b7cffb986` |
| `sft-math-openr1-math-raw` | `u029.part0000.jsonl` | 87,530,949 | `e9e946cd67ff00b08efa63d5089446a5e7e57e9ada77017ee4978335856881da` |
| `sft-math-openr1-math-raw` | `u021.part0000.jsonl` | 86,461,147 | `0272d6bd42c64c5dca1b950c15dab2d35db74feabad4090d7aae788c0167d3d8` |
| `sft-math-openr1-math-raw` | `u027.part0000.jsonl` | 86,741,896 | `2810eeca50a2fd909ae2d268203f467c274b849903c24b91435374e91adeede7` |
| `sft-math-openr1-math-raw` | `u017.part0000.jsonl` | 86,358,279 | `624fbfa7d77d26e1408d7f4cba8f19f3e650f9fa16b66f85f099abaeab829bbb` |
| `sft-math-openr1-math` | `u001.part0000.jsonl` | 164,760,896 | `a2a7ca7ed491d67627bea3df52bc8af652080b5e07d26addafc2db70f7fede9e` |
| `sft-math-openr1-math` | `u017.part0000.jsonl` | 165,282,504 | `087c24de3bafcd2b93e4373acdd0296c663b745a438fb57671271e7462d4be6a` |
| `sft-math-openr1-math` | `u005.part0000.jsonl` | 164,801,471 | `1cb8d818957d5efdde8745cf759631166616063838da74fca1da538b87b4459a` |
| `sft-math-openr1-math` | `u011.part0000.jsonl` | 165,560,381 | `626788110033364273165288e81585906e79acf97ea3ebdae50ba25058878427` |
| `sft-math-openr1-math` | `u008.part0000.jsonl` | 164,358,965 | `36649a5b08403330ac0ed51ee07c0523c4e3ffa25180617887e26e40c3d1fc15` |
| `sft-math-openr1-math` | `u016.part0000.jsonl` | 164,618,033 | `aca83ad1c95bc8774defa402951e4c7d37f0c2992675f4ba964c655a2f6c3b69` |
| `sft-math-openr1-math` | `u010.part0000.jsonl` | 164,021,158 | `915703d0931d91af8812cee5f8c1252ce12e1508f85f965d80dacad818993cf7` |
| `sft-math-openr1-math` | `u002.part0000.jsonl` | 163,929,606 | `5320e931abe03ec2cf37ad9c1555f05933c233c7ad74b14bdeb8d43e45a0b2e7` |
| `sft-math-openr1-math` | `u018.part0000.jsonl` | 163,567,923 | `fe3242c643956938787d2c05f3f73259d929f51849be7c1f8e3711da502322d6` |
| `sft-math-openr1-math` | `u006.part0000.jsonl` | 164,388,491 | `7d59a9ccb5abf2ec36efdbe28b27a56ab1c1f3779e8874257c51a2de53150b72` |
| `sft-math-openr1-math` | `u009.part0000.jsonl` | 163,829,207 | `7ed955a660b37f52e0d4917eb676ccf7cad0bbbd8a849f689555351230bd416f` |
| `sft-math-openr1-math` | `u007.part0000.jsonl` | 163,285,749 | `6806e7ef2c5a7d0c28a00b2128e3b9cdaeeea3cecb089cdd083c02f1af254d3d` |
| `sft-math-openr1-math` | `u015.part0000.jsonl` | 163,388,108 | `8ce74858ab2407fe37ba46f5cd8024a98e70a3d42ba765b3bc6865456d19411d` |
| `sft-math-openr1-math` | `u000.part0000.jsonl` | 163,630,594 | `60ced059bc1df6691124c3bf31b8dd0ff7fa0149c86977a73379f1e7a370afc0` |
| `sft-math-openr1-math` | `u013.part0000.jsonl` | 162,878,576 | `56f347a083ba636828279f5590f5c8e6f4f89bf0a3e7cb686ba34e26ff6b1180` |
| `sft-math-openr1-math` | `u012.part0000.jsonl` | 162,903,741 | `62a6479602a6edb1bcf622d33f5972aba2f4178b01def83baca581ed43700b2c` |
| `sft-math-openr1-math` | `u004.part0000.jsonl` | 162,897,106 | `edc0864c95975ae24e8f82412aed74487c29eefe0ac63aad4d60c2aa27fcbf1a` |
| `sft-math-openr1-math` | `u019.part0000.jsonl` | 162,790,199 | `de357d23c684f16ff0c0f74f05964110d834360b9c8d8c886106a0bb83b47bb0` |
| `sft-math-openr1-math` | `u003.part0000.jsonl` | 162,609,635 | `bb16ee687f274dadb33e2e95082d255e9d592d514425f118a7cf461a45eec7a9` |
| `sft-math-openr1-math` | `u014.part0000.jsonl` | 162,564,725 | `1fe2737b3b2e8a879614050338b127bfa752e5949fad42e943c6e2c45d2ad739` |
| `sft-rl-math-openmathreasoning` | `u094.part0000.jsonl` | 300,007,984 | `e50eff427cca942db5b995a50cf75d0495f161d2b01967cb340b16e9874d149b` |
| `sft-rl-math-openmathreasoning` | `u094.part0001.jsonl` | 219,430,477 | `44511464ff6ab6ac5d72e6cdbfe848d050f8ee01c0cee6c0e29c39f2b6bf004f` |
| `sft-rl-math-openmathreasoning` | `u108.part0000.jsonl` | 300,000,406 | `5723025cc31dc9e0cd2336920a495136e0ea1208bad2e4ba02de8c208cb45603` |
| `sft-rl-math-openmathreasoning` | `u108.part0001.jsonl` | 219,333,244 | `68ad4376aadf4cfa1c65359d7f508369ee240e2c11612ede8528b14d078b8603` |
| `sft-rl-math-openmathreasoning` | `u120.part0000.jsonl` | 300,008,393 | `0a1e0f01002660a90439659158ad69c5a83ceb9bd39bd8dd26a83bfd8add1baa` |
| `sft-rl-math-openmathreasoning` | `u120.part0001.jsonl` | 217,790,752 | `048f59ce2763007b08301d0e61353cf93561d50df6ed24fe264f9adfd2125c60` |
| `sft-rl-math-openmathreasoning` | `u020.part0000.jsonl` | 300,008,038 | `5db993a5942ad08e20798553d1bcb7551aacef66940c9e179b8734df943718db` |
| `sft-rl-math-openmathreasoning` | `u020.part0001.jsonl` | 216,931,281 | `6f149ff58416f680af836d81feef1f15f0462b6005cb90ede6cff0ad1744a4bc` |
| `sft-rl-math-openmathreasoning` | `u003.part0000.jsonl` | 300,011,715 | `8843561f0fb67229ae504f787500bcbafb50bba0fdaa853e2c5bc4cb30c75163` |
| `sft-rl-math-openmathreasoning` | `u003.part0001.jsonl` | 217,806,788 | `50c985dfcc68e72f72cced52119f062ba0d06151bdf44785370d0956e3d0add4` |
| `sft-rl-math-openmathreasoning` | `u124.part0000.jsonl` | 300,017,502 | `916174a129450ad815fc6e7ae4a06b960c2b26104ddcb75d35460b7a7e345934` |
| `sft-rl-math-openmathreasoning` | `u124.part0001.jsonl` | 217,063,047 | `4555a6d248e309165da6bc2634ce8569c2033f8dc4715f3dd1724cb1577dd9e3` |
| `sft-rl-math-openmathreasoning` | `u104.part0000.jsonl` | 300,008,540 | `44cbb8fb3e4244553835b7bf7d7e984f1c01380c16ca46165a3d02630680aeff` |
| `sft-rl-math-openmathreasoning` | `u104.part0001.jsonl` | 216,737,113 | `7efef3e008ba1b77475bc5624fc77aec60ce55046b46c80178a139329dc4c801` |
| `sft-rl-math-openmathreasoning` | `u143.part0000.jsonl` | 300,018,031 | `dde5002b3ec4fc38ff192f671c47e3024d164591e4e5d268e04c28586ca8973a` |
| `sft-rl-math-openmathreasoning` | `u143.part0001.jsonl` | 216,644,455 | `d3124320554b8f49c20aebd286788bd7cfd7ca642898b1781fcbb39d172f9d1b` |
| `sft-rl-math-openmathreasoning` | `u121.part0000.jsonl` | 300,044,595 | `8d14524962b2f58b0e53d2a70bce0f3f857c00e0a0a629ec2ba442310a0d4034` |
| `sft-rl-math-openmathreasoning` | `u121.part0001.jsonl` | 216,399,314 | `42413421bfdee28a584f82ea0caf3f7e1a6d06d11fd11f225f12f7e0db520a74` |
| `sft-rl-math-openmathreasoning` | `u076.part0000.jsonl` | 300,011,422 | `6c48b19a18d5a259974cdca92379e1f3b0d8b4c1535045f739a7e9e842ee41bf` |
| `sft-rl-math-openmathreasoning` | `u076.part0001.jsonl` | 216,218,920 | `c2c17deeeacaf6f76e20aa041a13b2e7d0219fa417ef764c8fec6cbc8b0de303` |
| `sft-rl-math-openmathreasoning` | `u129.part0000.jsonl` | 300,012,771 | `136dde1ad02b61995a81927383510614110eaf6addd68b691dbf8ec2955887b2` |
| `sft-rl-math-openmathreasoning` | `u129.part0001.jsonl` | 215,856,975 | `f8c5882c2598d3022ac0a28b2a8463381fc0aebb3dfa46b1b12bf8a92076549f` |
| `sft-rl-math-openmathreasoning` | `u032.part0000.jsonl` | 300,011,316 | `459b7d2c225676d6c125f4ed62fbca242d3998ca6c06aefb53d298289ed5798a` |
| `sft-rl-math-openmathreasoning` | `u032.part0001.jsonl` | 216,327,921 | `60ef98440893a7818e49c003aa1b6b713534e34523aad40d2428c6098554f376` |
| `sft-rl-math-openmathreasoning` | `u083.part0000.jsonl` | 300,028,190 | `c25c06eff451111781281252b1e5068c5f3b0e3e37c95a5d9b02c98eb0f2ebb0` |
| `sft-rl-math-openmathreasoning` | `u083.part0001.jsonl` | 216,496,088 | `441893bcdee4f0cd4f8ffa4947d83ac983dc84584f8f06f828a766deb652dee9` |
| `sft-rl-math-openmathreasoning` | `u138.part0000.jsonl` | 300,001,021 | `8d12d2a96a8464253f21f575b1307245aaa8e23c59cb9226c89456e51e3572dd` |
| `sft-rl-math-openmathreasoning` | `u138.part0001.jsonl` | 215,610,045 | `404e3f2f62217a7022a909c34174aaf6a4833a3d096bce948eb971dd634caa09` |
| `sft-rl-math-openmathreasoning` | `u084.part0000.jsonl` | 300,048,894 | `dffb3490b742ac57280331d0a12ab974b7d2a70b968838d4715bd773d3e98426` |
| `sft-rl-math-openmathreasoning` | `u084.part0001.jsonl` | 216,030,927 | `999affad92243edcf94ff23659058605b4141a63f519390597910f096516d3cb` |
| `sft-rl-math-openmathreasoning` | `u018.part0000.jsonl` | 300,016,999 | `a6640e174b53fc5a92363b0abd58ef8fb8242b3a663cb15799380e3f22110d31` |
| `sft-rl-math-openmathreasoning` | `u018.part0001.jsonl` | 215,807,858 | `5751744130e84009022b40f984fd5dc59e165666fc92f67261b4f7b8160068fa` |
| `sft-rl-math-openmathreasoning` | `u006.part0000.jsonl` | 300,038,763 | `0c05ff085703849fc55d87c3b6abd236b4f27bd0f64dd8f808f76b341b4ccfae` |
| `sft-rl-math-openmathreasoning` | `u006.part0001.jsonl` | 216,367,857 | `e559bdc4f52ce06a8c3c17422f8bd727a14a0e70f4dbe343b801da2d9a7d1b67` |
| `sft-rl-math-openmathreasoning` | `u126.part0000.jsonl` | 300,010,236 | `af4c0cb3c7f2f415f81975d95ed1eb4fa742962c5ac68075a48f3870e9367ad6` |
| `sft-rl-math-openmathreasoning` | `u126.part0001.jsonl` | 216,034,408 | `7e2d3e8add0efc02d350b0752bc9c4e8d9e0bdb61c99aec23ac01a49a1eb934b` |
| `sft-rl-math-openmathreasoning` | `u086.part0000.jsonl` | 300,016,736 | `21ea94cfeee428a0b681ecd49d31b2fd460643ac07ae875b253bd791ce31a910` |
| `sft-rl-math-openmathreasoning` | `u086.part0001.jsonl` | 215,726,639 | `f592e2ab7717f0f42d1b96fd341a4d1a3579dbf9be2f12b43029eef35ae708b0` |
| `sft-rl-math-openmathreasoning` | `u048.part0000.jsonl` | 300,041,202 | `7ed9edfb693e616c4a86de096ed615ea5f796ca8287f51f23e4f04449c0944c0` |
| `sft-rl-math-openmathreasoning` | `u048.part0001.jsonl` | 215,449,752 | `550b4502726c0edff8fab20c8eea3e2a474d740a3c25bfea96015f729716058e` |
| `sft-rl-math-openmathreasoning` | `u141.part0000.jsonl` | 300,022,977 | `4702945bb3e8da24846755b0d686f91f8b4410c8c7499290b06181d63e3ccbac` |
| `sft-rl-math-openmathreasoning` | `u141.part0001.jsonl` | 215,070,692 | `9e632a088032b33cf4f24be84b770e991cbf206325b86d03cdc3ea5747390cff` |
| `sft-rl-math-openmathreasoning` | `u001.part0000.jsonl` | 300,024,199 | `4d414136326fd43b427757f5cf48d2eaa9feaf88fa7143d45fe5886a7d10acbf` |
| `sft-rl-math-openmathreasoning` | `u001.part0001.jsonl` | 215,399,449 | `a1f38c7bf7b79e668e3a70d1e57e4c678480797e214b264affdab37258f507e8` |
| `sft-rl-math-openmathreasoning` | `u046.part0000.jsonl` | 300,002,131 | `a35a89680669791ca4b987653c648bcba14cfbaadb0ce4d77e75675094d5c97c` |
| `sft-rl-math-openmathreasoning` | `u046.part0001.jsonl` | 215,444,408 | `432de594693c3360310be10482e8cc18073a77c1c1215d25efc0503acc86310a` |
| `sft-rl-math-openmathreasoning` | `u039.part0000.jsonl` | 300,018,424 | `ad37bc7d15882cca5f63a7886dd255ed6491c1639c1b7bac0aef35d6f0b947c0` |
| `sft-rl-math-openmathreasoning` | `u039.part0001.jsonl` | 215,059,389 | `0f0e10b467f5cc58267979a500a830259a9e12c46b500fcec2bed43e98016f6d` |
| `sft-rl-math-openmathreasoning` | `u095.part0000.jsonl` | 300,008,856 | `6a52e3d74ffd5bede2620f048b0f1af524d982b5cb0cacc95be2ec4b0536f902` |
| `sft-rl-math-openmathreasoning` | `u095.part0001.jsonl` | 215,218,790 | `06769fd1a484ac93a948c75c05de1ea5ae411f209ae7ff8bbd884de1a2c8e1a9` |
| `sft-rl-math-openmathreasoning` | `u025.part0000.jsonl` | 300,014,540 | `19cf7adf5d9fc4d9fc540554167817976ff8fbf183cecc0aac0356f0b34b17cf` |
| `sft-rl-math-openmathreasoning` | `u025.part0001.jsonl` | 214,637,199 | `78dd775f023d2e5a21e2cb2d6d7ab8a592da6fa97b9bbcb309a8d80a1c8d9ff8` |
| `sft-rl-math-openmathreasoning` | `u101.part0000.jsonl` | 300,023,589 | `9178f310149ea900ada7aa1ac564515c9793025f60e209e43c47eb996dc2da87` |
| `sft-rl-math-openmathreasoning` | `u101.part0001.jsonl` | 215,137,490 | `3a79d870bc919f740c7da58802d6f57f241220c455695a4ff8dbfe25ed78e406` |
| `sft-rl-math-openmathreasoning` | `u017.part0000.jsonl` | 300,005,761 | `e283b018b2e8f449191b21a3c01b0066235a20e61e653b09bada616cc75c4b22` |
| `sft-rl-math-openmathreasoning` | `u017.part0001.jsonl` | 214,529,626 | `67435259fbfa7309594bdffbba7679a6576be79d6651908baf8163ed1ffbda9c` |
| `sft-rl-math-openmathreasoning` | `u127.part0000.jsonl` | 300,006,204 | `a3fedf57b7243f5a23cca8527449b286b322408027897d6fccfe1c253ea29540` |
| `sft-rl-math-openmathreasoning` | `u127.part0001.jsonl` | 215,071,520 | `9f7761e46e3410814c0565efa38658ca6fa65c6ee64261cb736d6cae4ff7d0ec` |
| `sft-rl-math-openmathreasoning` | `u072.part0000.jsonl` | 300,015,272 | `6990aa5a280cc59435245885a987b91be483e3c8056159d10b1ee315ebbcfe20` |
| `sft-rl-math-openmathreasoning` | `u072.part0001.jsonl` | 215,069,199 | `599e11d62e44cbd5761d70693d83d733f9b34ad31dcc6228247e0d23abd9a7d7` |
| `sft-rl-math-openmathreasoning` | `u033.part0000.jsonl` | 300,037,146 | `7c2f8ea07b49fb20bf1bc3694e67292a8168f010e1777e415b79893ab473464c` |
| `sft-rl-math-openmathreasoning` | `u033.part0001.jsonl` | 214,743,909 | `29fe0fd975f744bf8b89bd78336fd787e6e77f7fadbd7bb8a2e6a8d440e2f9c6` |
| `sft-rl-math-openmathreasoning` | `u016.part0000.jsonl` | 300,011,434 | `3c9d00964fb102b6ea4c50cb413d07a86a0f822ebbe9a37fca6677d9fb9686f2` |
| `sft-rl-math-openmathreasoning` | `u016.part0001.jsonl` | 214,586,974 | `19ca34f97d43636c33793f62bf58ea7c94e9f857c64570ec137cd3313770ce01` |
| `sft-rl-math-openmathreasoning` | `u050.part0000.jsonl` | 300,029,312 | `b47a8e504ebec306052397ce5829efbf6043578014b2680e246e50ee4abbcdf9` |
| `sft-rl-math-openmathreasoning` | `u050.part0001.jsonl` | 214,877,380 | `1d1fc824836518211e8d85532737420534fa57a421e4340a7e8ed136336a19ca` |
| `sft-rl-math-openmathreasoning` | `u109.part0000.jsonl` | 300,010,947 | `9d2b08fac5d15db19ca56f7bdb666d9958efd020a65b06990f2d3ddb49005369` |
| `sft-rl-math-openmathreasoning` | `u109.part0001.jsonl` | 214,962,734 | `40f4fc3cd65a309468352a4b714e60fb9eeaed5c3780e0b1257f06efab6c18cc` |
| `sft-rl-math-openmathreasoning` | `u098.part0000.jsonl` | 300,006,668 | `0b9f88cd2e6dc7c0da546a8e4d434bf795102a58f70ddff3bf743c9e303266f0` |
| `sft-rl-math-openmathreasoning` | `u098.part0001.jsonl` | 214,585,329 | `9d4ac8a026f4d3e057645a8cb513a7a7e50da8a14461c783dfebf82d1b2be8ea` |
| `sft-rl-math-openmathreasoning` | `u022.part0000.jsonl` | 300,002,607 | `f48bb7e2a94ff336b7afc71f18549784ced06dbb4adda3f1f2f40475345aa4eb` |
| `sft-rl-math-openmathreasoning` | `u022.part0001.jsonl` | 214,432,085 | `5d6dfcdefd4d530a72410089bafe23ae926cf268ba5ff381f0a6bb8b96f505f2` |
| `sft-rl-math-openmathreasoning` | `u035.part0000.jsonl` | 300,025,508 | `ef080ba8e532761f9aec7fd455f9564cc67a9bda689d64bdb63a386e14a77654` |
| `sft-rl-math-openmathreasoning` | `u035.part0001.jsonl` | 214,706,027 | `c89115b3ace6150b81493cdf5e0e1b8600c3a5dddc31a1f01b05a64e280e56de` |
| `sft-rl-math-openmathreasoning` | `u140.part0000.jsonl` | 300,000,643 | `0709cc334a76078a544dcf51e82d89eb9b0cb6a11f3c8ea8354954482a4626ac` |
| `sft-rl-math-openmathreasoning` | `u140.part0001.jsonl` | 214,761,897 | `a4cd34f5e22eaf887518c5bf126f3d7e9ec20991ac17651c954471255148069c` |
| `sft-rl-math-openmathreasoning` | `u093.part0000.jsonl` | 300,017,371 | `5550149b03c168baaa0e510ac6e6830606abd96b466d24c33bc1f7a023048b89` |
| `sft-rl-math-openmathreasoning` | `u093.part0001.jsonl` | 214,709,207 | `29ce6493daddd55eb1da160787c5bf592939483e83495d33bdb32d52e2f8749f` |
| `sft-rl-math-openmathreasoning` | `u061.part0000.jsonl` | 300,027,142 | `63a9db0a7367c26a83ef403b043a8dbd98739cece9516787433648d1becba225` |
| `sft-rl-math-openmathreasoning` | `u061.part0001.jsonl` | 214,809,126 | `dd14be7dd2c4c4b825c5f5033d90778abc07a1d53401da60e3c0d28e25353630` |
| `sft-rl-math-openmathreasoning` | `u092.part0000.jsonl` | 300,007,498 | `dbf877d5c2a6ca7af54437258cf654b72f8cb3581ac2918dcaa8b016c110386a` |
| `sft-rl-math-openmathreasoning` | `u092.part0001.jsonl` | 214,669,015 | `9dfb9b510ea6c811f707f5742dd87abe6a67e7539f99d5fa2339672121e6d3eb` |
| `sft-rl-math-openmathreasoning` | `u078.part0000.jsonl` | 300,001,063 | `d391ef107fe505d95a59dc1a6ce6bc77225e64e4dfbfa68f9a9186c364d30322` |
| `sft-rl-math-openmathreasoning` | `u078.part0001.jsonl` | 214,415,084 | `559634ab4d2730567df213928c6bee01a2b8063bab735b5810c9461fd0fbd455` |
| `sft-rl-math-openmathreasoning` | `u090.part0000.jsonl` | 300,003,355 | `de6fcaab2a8259ca0ba7d4085da92fe8ec75c6ee067fac8abdc81d5eb7044b2a` |
| `sft-rl-math-openmathreasoning` | `u090.part0001.jsonl` | 214,661,607 | `6a9c48a500addb75a94229cc42e088f28c40b8cafa6bc78ede171731e5a53d79` |
| `sft-rl-math-openmathreasoning` | `u043.part0000.jsonl` | 300,013,485 | `e900d875d227132496e514199f3b06625e4478013025d092966b72826b31d062` |
| `sft-rl-math-openmathreasoning` | `u043.part0001.jsonl` | 214,399,561 | `72b135469e25a4d4c2eba037d12653529d2aa1390c071bf723b60e93d05dcbf4` |
| `sft-rl-math-openmathreasoning` | `u029.part0000.jsonl` | 300,007,339 | `44a20038e7c9a38b73f936ba2f9ed67d9d268d029e76737a502c85435d969426` |
| `sft-rl-math-openmathreasoning` | `u029.part0001.jsonl` | 214,495,270 | `329737a03b0561883e85aa736787925a72d620f3be374e0332f70f12d9263fc8` |
| `sft-rl-math-openmathreasoning` | `u014.part0000.jsonl` | 300,005,958 | `61140d9913b3a1af089db82b9b45d93f7844657a1189cc06b3d995a416b85b94` |
| `sft-rl-math-openmathreasoning` | `u014.part0001.jsonl` | 214,827,587 | `99e4e4627a898c45902e9b59018abb3d75db769cb384d09b8813f054d8a095e0` |
| `sft-rl-math-openmathreasoning` | `u002.part0000.jsonl` | 300,002,307 | `c50f11183be03f461fbd86cdb331566c49c9a6b4a389489215295dbcc480cf67` |
| `sft-rl-math-openmathreasoning` | `u002.part0001.jsonl` | 214,808,899 | `a344afa1ce27a2eb380ee10a1ed7a310936c7e12379d28fe117c20720b6e580b` |
| `sft-rl-math-openmathreasoning` | `u142.part0000.jsonl` | 300,011,018 | `644b88c1941c8ef6a971a6eebc664b482e1996fff50d9c675436e260c95d1ca7` |
| `sft-rl-math-openmathreasoning` | `u142.part0001.jsonl` | 214,666,475 | `ae332a0b33998589b0a98114f3f80adde33872a867bdddf36cb132178015ce10` |
| `sft-rl-math-openmathreasoning` | `u082.part0000.jsonl` | 300,012,098 | `22e2596a1f367659442dc07afae7ed4b44f3c4d1067d0b3ed254a3aa795e8386` |
| `sft-rl-math-openmathreasoning` | `u082.part0001.jsonl` | 214,547,401 | `4cc68f11c460709c1bf49b84ee68a21bf718311ce33dff0580da90c39ce2c38e` |
| `sft-rl-math-openmathreasoning` | `u085.part0000.jsonl` | 300,013,306 | `8ad8c145dee8ad84b8eff8ebb82426b586a0f879e6a8a047ba0bdf202ffec239` |
| `sft-rl-math-openmathreasoning` | `u085.part0001.jsonl` | 214,124,736 | `249a0f2b1387a4daa72a739a4f11d61cf6989ee556afc200c652e6a4a3f71ae0` |
| `sft-rl-math-openmathreasoning` | `u042.part0000.jsonl` | 300,017,905 | `5e18c6c54d47a4c1fac476b00502ad0579ccec571f60bff9b47343b92891a960` |
| `sft-rl-math-openmathreasoning` | `u042.part0001.jsonl` | 213,998,839 | `5464898dcf3d69e913120a5184cdccf1b375f45d389dcbef06294281c5a7d172` |
| `sft-rl-math-openmathreasoning` | `u070.part0000.jsonl` | 300,015,552 | `aaaea1f61d56fe1c4913f2b9ddc56afb424351734529764cab1f66564d4fda67` |
| `sft-rl-math-openmathreasoning` | `u070.part0001.jsonl` | 213,946,144 | `49d357a24ea39208b2df42eead2d9e2456a80e1493a48dc61b7122119213edd2` |
| `sft-rl-math-openmathreasoning` | `u034.part0000.jsonl` | 300,003,551 | `4a8544f69f89483da2aa879bfbf89e603f3ebe4e7056113f51703a97217b303f` |
| `sft-rl-math-openmathreasoning` | `u034.part0001.jsonl` | 214,533,383 | `186054ad5841bb0b3592c03a05701082c6cb4b51f410c4a020d96a4cb5dae7d0` |
| `sft-rl-math-openmathreasoning` | `u055.part0000.jsonl` | 300,023,812 | `8732c9bc0765e9d84a2df39d8e0cb39d984efd8d9d70df73340ec20e64a2e0c1` |
| `sft-rl-math-openmathreasoning` | `u055.part0001.jsonl` | 214,275,113 | `5a40d7fe839b65d6cf789f565d12314ecdd955b08ae9d236b26ce0922f986337` |
| `sft-rl-math-openmathreasoning` | `u015.part0000.jsonl` | 300,001,868 | `feb81afe0601700a90f88452d1bba71bd799f4d2042692a0de02b2e3a4f53ffa` |
| `sft-rl-math-openmathreasoning` | `u015.part0001.jsonl` | 214,200,749 | `4fe8ea57b742bfa24e6bb44c079c48a556d0be7e636a40ede5e50505c53034a1` |
| `sft-rl-math-openmathreasoning` | `u132.part0000.jsonl` | 300,004,633 | `907ec43ecf50f6f4fd4a030e728c4b25b7e1444382448f06e57ed66807d79c1b` |
| `sft-rl-math-openmathreasoning` | `u132.part0001.jsonl` | 213,976,077 | `0e0ba283fc141f3b394458beab81cac1e0ab90c8f783a3a77ffef2a5b27d9aed` |
| `sft-rl-math-openmathreasoning` | `u071.part0000.jsonl` | 300,007,356 | `4ed72d4d443e21c97158ee4354e16f69048972792ccca4c7650c1e8f76332e3b` |
| `sft-rl-math-openmathreasoning` | `u071.part0001.jsonl` | 213,404,809 | `8698dc99aed68cd272c664472616013f23c8838a4603165b4352d6e1294b4b46` |
| `sft-rl-math-openmathreasoning` | `u063.part0000.jsonl` | 300,023,923 | `40311a80f6c5e2c20bec60f766b60a5c8d6da7408db7bdce8fcae905a5b36fb1` |
| `sft-rl-math-openmathreasoning` | `u063.part0001.jsonl` | 213,789,820 | `72e2a1734a2e108ac52b6a1d301f4d7ac7d283fa5a26aaa415cdc6599fbb42c6` |
| `sft-rl-math-openmathreasoning` | `u116.part0000.jsonl` | 300,001,052 | `edd68e2a69ca1237cfa992e77c2ea87d2fcf52c73e52644cf87978895da8ea8d` |
| `sft-rl-math-openmathreasoning` | `u116.part0001.jsonl` | 213,981,774 | `05b0ba32e3dfce81d3713f066b5e6391c65a3c65f37a439e76c19498575a65ae` |
| `sft-rl-math-openmathreasoning` | `u087.part0000.jsonl` | 300,016,032 | `85c6f618afbe9f90eb8ad05a4ee7d15fc7c19c432ca842c354f8f55a025657d5` |
| `sft-rl-math-openmathreasoning` | `u087.part0001.jsonl` | 213,606,599 | `83ef941b1bb7d3e777a84efe9ed6e38026e8673ae0549f82389cb396d1ff7e8a` |
| `sft-rl-math-openmathreasoning` | `u133.part0000.jsonl` | 300,020,330 | `9bd1e0892249832722fa35bb27859ba44633e2ce6e091cc32d87d27b393bfade` |
| `sft-rl-math-openmathreasoning` | `u133.part0001.jsonl` | 213,831,122 | `457da800fe0b90483e5ef0c046f2d7d60cbb1d0daf2c821178ecf809b35d5568` |
| `sft-rl-math-openmathreasoning` | `u118.part0000.jsonl` | 300,017,442 | `ed3b625fef7bffd386a24edad6512ec485f6c96058ae22b83d23445ef210113e` |
| `sft-rl-math-openmathreasoning` | `u118.part0001.jsonl` | 213,764,318 | `b3b1ec176289ef5bd289b68d2599972abfdcc5a0de106afe1008e8bb65c19a63` |
| `sft-rl-math-openmathreasoning` | `u079.part0000.jsonl` | 300,015,733 | `5574b550fe2872c98d04dbc4bbe72732681d988b15e54f24d542097568e88212` |
| `sft-rl-math-openmathreasoning` | `u079.part0001.jsonl` | 213,899,711 | `58bae34330741436a67fc575378d79fa399bdc53f3eb605a38889e897e903189` |
| `sft-rl-math-openmathreasoning` | `u031.part0000.jsonl` | 300,018,123 | `2ad9dbcff4755d80f87c3bbd9cd63750b7d98e5bb166294bd3156ea9bdf264c9` |
| `sft-rl-math-openmathreasoning` | `u031.part0001.jsonl` | 213,664,295 | `239e894708ef2a74325c897699cfb4e1206a034a7db9ba2489c5872628669630` |
| `sft-rl-math-openmathreasoning` | `u028.part0000.jsonl` | 300,008,474 | `d617e965e1c4ff663bd8bc064762697663d9ef0e67641012939a50b22e80a4d0` |
| `sft-rl-math-openmathreasoning` | `u028.part0001.jsonl` | 213,511,319 | `55e92b17e8579f63060cf02c141b66439de5e965eb65b0529fde60b0177fd5da` |
| `sft-rl-math-openmathreasoning` | `u041.part0000.jsonl` | 300,009,869 | `2a7e3898c8c6941c76a1943eef0fe8ee098497c59fd452a86a5b92a833c20154` |
| `sft-rl-math-openmathreasoning` | `u041.part0001.jsonl` | 213,260,392 | `0fda2a2c8114adf1a4acd4d7dabc84ef19e1f1b6e4ad18fcc46a9292dc1af745` |
| `sft-rl-math-openmathreasoning` | `u044.part0000.jsonl` | 300,023,823 | `f09492faeb8f93732191dd7f26bd0abcfdab3ac1328678069da8dc6ba181d29f` |
| `sft-rl-math-openmathreasoning` | `u044.part0001.jsonl` | 213,449,195 | `fe6100b280a0ab37175ba21066925f9bd23de0957a7216a52b4b8fa5959cf6bc` |
| `sft-rl-math-openmathreasoning` | `u007.part0000.jsonl` | 300,009,268 | `80ff9577b746b9f1655e698833e851a51b045aaef4d70c840f5313fcff6cb324` |
| `sft-rl-math-openmathreasoning` | `u007.part0001.jsonl` | 213,643,474 | `230903ba0613fd9e34f5471f099869453f51dc2503221fcc7240d30614d3cfc7` |
| `sft-rl-math-openmathreasoning` | `u052.part0000.jsonl` | 300,021,172 | `2432092342dec96e31bf210abe2f6bb077fc1865094723a6f797225e17df8416` |
| `sft-rl-math-openmathreasoning` | `u052.part0001.jsonl` | 213,785,302 | `574ece59baeec2caf1ad0a86dcb68c26228b563835811bcc618f213a5f3d1670` |
| `sft-rl-math-openmathreasoning` | `u136.part0000.jsonl` | 300,021,597 | `af3e4a7d767a08d53ff6b97960e89e5a205a7e11ccb7a7fd8af703cd6c6d5926` |
| `sft-rl-math-openmathreasoning` | `u136.part0001.jsonl` | 213,369,343 | `6130437fe5b8995de9190bb0332df944cf81cf6724fff870fb643e792c06cf50` |
| `sft-rl-math-openmathreasoning` | `u111.part0000.jsonl` | 300,012,270 | `60dd6b18bd0c9e1490924a177e0b4ed9984dfeb9f3f1d6c2996d75215a90923f` |
| `sft-rl-math-openmathreasoning` | `u111.part0001.jsonl` | 213,484,021 | `0604a8defcc46648bdaf87b725e12d93b5432b2f1a0375d54b99343e0b8fc2ad` |
| `sft-rl-math-openmathreasoning` | `u065.part0000.jsonl` | 300,000,820 | `12528ad746234ee8c8ebd423aaa43ce274cedf2402a3394f9de63d7b51ed6260` |
| `sft-rl-math-openmathreasoning` | `u065.part0001.jsonl` | 213,812,322 | `e5ac0ada6becffb312032b7daafe0fb85a68228095191fafa23ec41823efcfe3` |
| `sft-rl-math-openmathreasoning` | `u010.part0000.jsonl` | 300,001,112 | `aaa170c494299faf5f5e2ddfddcbd6918510178ebcfbfc7144c0791f142839f2` |
| `sft-rl-math-openmathreasoning` | `u010.part0001.jsonl` | 213,160,037 | `a4904cc22db2e38991c32bd424118726278db57f7cb0c6684b372c3e7b113d39` |
| `sft-rl-math-openmathreasoning` | `u051.part0000.jsonl` | 300,008,049 | `6d0dd1b58b3b2c8f3f732891446b3eec0602d65fb65bb2485640e41adc907111` |
| `sft-rl-math-openmathreasoning` | `u051.part0001.jsonl` | 213,182,957 | `34aeff0cb34d06ff93dbc2eedd9658ea7234b5b80b289df82911b79516737dcc` |
| `sft-rl-math-openmathreasoning` | `u062.part0000.jsonl` | 300,049,810 | `af5c959a916f812ffb83bdbf971e02bedccb6972b606758fbf391c87063a164e` |
| `sft-rl-math-openmathreasoning` | `u062.part0001.jsonl` | 213,367,010 | `c0b5b691483b189740033b155b1b55bb6fd50af43926bd6cfe080026b857cd3a` |
| `sft-rl-math-openmathreasoning` | `u060.part0000.jsonl` | 300,023,488 | `a680fb31c56089cdbeafc8a76d169ad40a250625b3b82589863632e85ab5516f` |
| `sft-rl-math-openmathreasoning` | `u060.part0001.jsonl` | 213,585,851 | `89dde4a940cebd6ba1a1aa3a9e86a29a15f47ecdf950337db9f29c8eb96aade6` |
| `sft-rl-math-openmathreasoning` | `u036.part0000.jsonl` | 300,021,950 | `183d48808abe3d4c37640acba7c7312cafc5d99a89c211d8a2efe1b3339beea9` |
| `sft-rl-math-openmathreasoning` | `u036.part0001.jsonl` | 213,341,607 | `b646e23f6b86ea7f073fccdc73412f48baf8df48e0bc04850d92eeceba66b8a6` |
| `sft-rl-math-openmathreasoning` | `u005.part0000.jsonl` | 300,001,751 | `e71d116830b5fddffaeeb03455f319b201c21fc5fc9e6a665ba56d8008fbbf5e` |
| `sft-rl-math-openmathreasoning` | `u005.part0001.jsonl` | 213,379,284 | `e0d1910e19f67ef641fd51780707a67ff5e41a32d0a5328f4c5d13e7d271b071` |
| `sft-rl-math-openmathreasoning` | `u053.part0000.jsonl` | 300,012,380 | `d2d26ab61d034aa39f2175be75423a5ed01b4b2d8975e7e620a66651ba43b0be` |
| `sft-rl-math-openmathreasoning` | `u053.part0001.jsonl` | 213,030,134 | `1c0e674facc2009a52f3bde7e31a1db7d0255eb77444434a96705f9d26875878` |
| `sft-rl-math-openmathreasoning` | `u139.part0000.jsonl` | 300,007,123 | `f87d1fdc072d4cc090bf266c75d77eb7d65b38dd9a595896be764abdc9431c2a` |
| `sft-rl-math-openmathreasoning` | `u139.part0001.jsonl` | 213,131,747 | `cd3d71d862631a7ee050f7a2172b588345960f7fbc111c4bb26af91f2d285610` |
| `sft-rl-math-openmathreasoning` | `u037.part0000.jsonl` | 300,011,981 | `3feb5d7c78993469e805992398d319af37a73e64b1ec9c5147ef593baf6c5565` |
| `sft-rl-math-openmathreasoning` | `u037.part0001.jsonl` | 213,242,853 | `633b05b656da7f8c15fcea692271c61e4666fde2e6fe20a02f6fb1aed9d3630d` |
| `sft-rl-math-openmathreasoning` | `u024.part0000.jsonl` | 300,032,023 | `00acb893ae6c797933814c7c4cf53819fbe94cce133dba6fd684d5423247b775` |
| `sft-rl-math-openmathreasoning` | `u024.part0001.jsonl` | 213,195,929 | `a4f9ceb1a4c91be4887995daf51c6c38372857dd28aca6f2216da038be3e5cfa` |
| `sft-rl-math-openmathreasoning` | `u135.part0000.jsonl` | 300,027,381 | `93fe88b4682a119e2de701c871eca2169c2c596181fb587670796847775e90dc` |
| `sft-rl-math-openmathreasoning` | `u135.part0001.jsonl` | 213,240,395 | `ca9f9b75506657eb91164c8d3bdd2eba2c7d77f270dd881349d47049fb346cd9` |
| `sft-rl-math-openmathreasoning` | `u106.part0000.jsonl` | 300,028,842 | `6bbd923b3bcd8cdbf39a630b03ca5b79c1bdc43c443a497be593c07deb9781fd` |
| `sft-rl-math-openmathreasoning` | `u106.part0001.jsonl` | 213,194,376 | `f6bc6c0b57ccde7dfaddf89de62e10b9651a3caadb3189cb6a0a10b9383ca163` |
| `sft-rl-math-openmathreasoning` | `u091.part0000.jsonl` | 300,023,223 | `390a99c0bc716de6e397766a86ee2964fa4c8a5644b359f823e1b9a86bd703f2` |
| `sft-rl-math-openmathreasoning` | `u091.part0001.jsonl` | 213,279,251 | `d590c0f7f863b96efa72c1fbdf0c533ef2d6352475585400ef90de6227bdf3cd` |
| `sft-rl-math-openmathreasoning` | `u119.part0000.jsonl` | 300,035,967 | `7f1a0e7a144da16fd275109ed1959bf96a7c806f7fa899989da97fcf55987f70` |
| `sft-rl-math-openmathreasoning` | `u119.part0001.jsonl` | 212,760,853 | `628899bfc92ab7c544435d1b2a62a95204b8d4caacde9530ba54b2d0cf535306` |
| `sft-rl-math-openmathreasoning` | `u099.part0000.jsonl` | 300,032,908 | `e21bf8b267f2ab009ed9df159bfb6956699265b8c0a4076c4b82c649980f8513` |
| `sft-rl-math-openmathreasoning` | `u099.part0001.jsonl` | 213,197,040 | `54645cd4e75214ed4d600731b8d235bb1a811ec19a91252c80c16689da45d506` |
| `sft-rl-math-openmathreasoning` | `u073.part0000.jsonl` | 300,002,363 | `63e7f0478777365c58540e481d8a983c464bc41eb6fbfdea57fd8fbbef099cd6` |
| `sft-rl-math-openmathreasoning` | `u073.part0001.jsonl` | 212,939,377 | `e528d434f13cce92eb316ad773b4f90696ef08c434b4f0257305889ce623e6a9` |
| `sft-rl-math-openmathreasoning` | `u114.part0000.jsonl` | 300,011,055 | `47af0167fab58ac537f122322c0be2d48274b0372a99dda7ac6c66411e0a9b2b` |
| `sft-rl-math-openmathreasoning` | `u114.part0001.jsonl` | 212,565,293 | `019a73525a180f1ffcf698220217ecf341c90bc6d0d03628a0e0e7e589e4263c` |
| `sft-rl-math-openmathreasoning` | `u057.part0000.jsonl` | 300,017,448 | `5b5d9929bdef7a2a971e5443e7696adfe0bf8423aba6c9cf2c843e14704a785e` |
| `sft-rl-math-openmathreasoning` | `u057.part0001.jsonl` | 212,291,106 | `dd20783689254d09ca010c232fee03f8e2835469c3e381a5b42554b41bf34ed8` |
| `sft-rl-math-openmathreasoning` | `u074.part0000.jsonl` | 300,005,913 | `a56c268a1f6aa29b5f32bfbf58a288b0aa334938aa60a9dc8810708ab270f036` |
| `sft-rl-math-openmathreasoning` | `u074.part0001.jsonl` | 212,962,930 | `86d7dd9dbb515c12e91a7a680543418c12e2672ba2b6e47b94cf57e0435908c1` |
| `sft-rl-math-openmathreasoning` | `u027.part0000.jsonl` | 300,006,488 | `4f3f365a1bdbc185609ff175b5d09310d5f665e13a95428ac30625556bb98f94` |
| `sft-rl-math-openmathreasoning` | `u027.part0001.jsonl` | 212,981,389 | `0caac7ef14fc86d02dbcff203da5e791130ab566c29ded10db00121f2c63600d` |
| `sft-rl-math-openmathreasoning` | `u047.part0000.jsonl` | 300,004,143 | `3458b7e011afefc72bdb6dfa9521848aeff9bd213497c482ceb8e8abe3ea20b4` |
| `sft-rl-math-openmathreasoning` | `u047.part0001.jsonl` | 212,739,301 | `9afe9f87205164c1c26f5a35d379daa69ce1a0ededa90f8b515599922b730ec9` |
| `sft-rl-math-openmathreasoning` | `u112.part0000.jsonl` | 300,010,648 | `612ce96f1811b48aa70b4bf3fbd0b5e2cdce4d10571bec3532fddeb883ef30ed` |
| `sft-rl-math-openmathreasoning` | `u112.part0001.jsonl` | 213,223,931 | `954bbf2f35351881f5bf13a96cc5f90ed2219052e93259d7972517c0fd4ecf57` |
| `sft-rl-math-openmathreasoning` | `u064.part0000.jsonl` | 300,012,901 | `eb447ec20a83b159c64401a2265f1a84d5b0ac4215ed794c9e6ad90b46864fea` |
| `sft-rl-math-openmathreasoning` | `u064.part0001.jsonl` | 212,989,986 | `4bc7331b75cdaa0ca5f50584a00463530cd7f26b11f2624480dfe04f8fbb238e` |
| `sft-rl-math-openmathreasoning` | `u115.part0000.jsonl` | 300,022,696 | `e7a7d8b8153a62da9f6f6e39bee1fa039d0f3e85bb671cbbf85f744252631dff` |
| `sft-rl-math-openmathreasoning` | `u115.part0001.jsonl` | 212,865,839 | `553889e002ada359536ec3af414ff756b47996703c9140fc6055f70954d46bf6` |
| `sft-rl-math-openmathreasoning` | `u045.part0000.jsonl` | 300,029,888 | `33d50f3dc957f1ba72862854fa7d0d6e72005ea5f3306301ba3d11d8028cb579` |
| `sft-rl-math-openmathreasoning` | `u045.part0001.jsonl` | 212,780,571 | `caac1c124981e836a750e87de8c64f7e524230725a2c3c0245af612bf11661a5` |
| `sft-rl-math-openmathreasoning` | `u040.part0000.jsonl` | 300,002,080 | `985bad7df9941270f072013966ca2fe62f1b7fb3881858f817fc601c55e528cb` |
| `sft-rl-math-openmathreasoning` | `u040.part0001.jsonl` | 212,417,747 | `8c8fd949782287f8b802647f3d75be377ccd133e6ebd902bd6106b367dcc65d9` |
| `sft-rl-math-openmathreasoning` | `u097.part0000.jsonl` | 300,003,681 | `9f029f33aa6f2742f7fecbc4a1c2583c137cfc912d9345472973a0de012b4d94` |
| `sft-rl-math-openmathreasoning` | `u097.part0001.jsonl` | 212,687,341 | `69b4f7498705ca12c85f3310af108424db7bc7b1940c455d4335a23572a18c41` |
| `sft-rl-math-openmathreasoning` | `u100.part0000.jsonl` | 300,027,093 | `e20a2a5f8601fba1d4b3c2747395534316a2dc3cd9b8230d9de0e11223e69135` |
| `sft-rl-math-openmathreasoning` | `u100.part0001.jsonl` | 212,743,541 | `748130d4791fc2cf832477f1ffed2b825d778bce09a8794f108553fa9c1be051` |
| `sft-rl-math-openmathreasoning` | `u130.part0000.jsonl` | 300,020,012 | `cc3e13d6140b51b9d711a048ff993b8a755147e2a37184dcb6db7e0b8e54cc56` |
| `sft-rl-math-openmathreasoning` | `u130.part0001.jsonl` | 212,654,908 | `4f4589e10e39c53da8328e96e8d43bc306305e2e8a70b9d38b1e2a7811842589` |
| `sft-rl-math-openmathreasoning` | `u026.part0000.jsonl` | 300,019,618 | `e2bf36c7fcacb461b8af4f3e87d19c2df02ca34d1141f1b456cb0b3e5b54c9a9` |
| `sft-rl-math-openmathreasoning` | `u026.part0001.jsonl` | 212,683,155 | `97bb6dfcc08b8b4ffda8113a9354c28534f9af3cb7a22b5ed0557ef0a3348783` |
| `sft-rl-math-openmathreasoning` | `u080.part0000.jsonl` | 300,033,974 | `eb6acdee871c1988b33b76ef0df0ffd7ccbb54b5661b67720436d16a6d831042` |
| `sft-rl-math-openmathreasoning` | `u080.part0001.jsonl` | 212,504,346 | `3dad3af17badb3939adea312866909e18b1f305332790e047cae665bf593b4ec` |
| `sft-rl-math-openmathreasoning` | `u107.part0000.jsonl` | 300,016,521 | `4b1602db4b6f957c6274ebe95fdd50831a7001b3e89286c41818921cbd3d0cb4` |
| `sft-rl-math-openmathreasoning` | `u107.part0001.jsonl` | 212,387,168 | `d785ce146062cf7a9705dbc90d0941ac0f29161348d9bcde5fb396748184a3ba` |
| `sft-rl-math-openmathreasoning` | `u008.part0000.jsonl` | 300,005,632 | `1733681f0810a92610a85102225518628f053a96f093e403f5225c948fe59a53` |
| `sft-rl-math-openmathreasoning` | `u008.part0001.jsonl` | 212,590,083 | `c570ee5d68bd743d58e083a3a91ca5909514c44255f5589706800c92e5f85681` |
| `sft-rl-math-openmathreasoning` | `u038.part0000.jsonl` | 300,014,762 | `f6e00674eddc81cd174b7b22a4626d23e14ec9a51d831591484496ed9b6f2ce4` |
| `sft-rl-math-openmathreasoning` | `u038.part0001.jsonl` | 212,332,590 | `c466a2679001c7786ce9eb34146f7825c06335a14ce6f5cc85d1e6534e7760ff` |
| `sft-rl-math-openmathreasoning` | `u096.part0000.jsonl` | 300,013,538 | `ea772257a51cdd03f406db7b1d822a59ec2d9092b8cff95836b3e6192354f62a` |
| `sft-rl-math-openmathreasoning` | `u096.part0001.jsonl` | 212,286,317 | `979507a86a8bb0fde10c9ded70fcbb84eebddaf5e5c48775a10dc540abe0f8c4` |
| `sft-rl-math-openmathreasoning` | `u128.part0000.jsonl` | 300,025,380 | `aff3f2720cde7bf6fae09b4f6eb5898fe19b9dee325d868bac50c9d0fc20848f` |
| `sft-rl-math-openmathreasoning` | `u128.part0001.jsonl` | 212,412,524 | `4ace20673fb9b07d162ae1a5ffc81027c687f80510e35ffb264e26c11a0b0d1c` |
| `sft-rl-math-openmathreasoning` | `u102.part0000.jsonl` | 300,002,848 | `8d70776eb1daee4330be634e9276ecbc57f409cc9bd2ae7bf26005ae2440b0fb` |
| `sft-rl-math-openmathreasoning` | `u102.part0001.jsonl` | 212,095,371 | `caca9a2d8b5d32736d0d96e7b0f48c3aad2fa01a8687a84e322bed5a0235f45e` |
| `sft-rl-math-openmathreasoning` | `u069.part0000.jsonl` | 300,004,730 | `bc3900630a0008b31c85918b6a2a06dd0f41bc547e833118cecca7e22dfa636a` |
| `sft-rl-math-openmathreasoning` | `u069.part0001.jsonl` | 212,277,181 | `b302371f5780965b4282d8b37dddd36c0b724fad78e8d7d84a656a4467eebc71` |
| `sft-rl-math-openmathreasoning` | `u122.part0000.jsonl` | 300,007,597 | `a0397b82a6de3d5ef13f96b8e3795f5ec59adc021a5f1f1bfa99f55670f801b5` |
| `sft-rl-math-openmathreasoning` | `u122.part0001.jsonl` | 212,081,328 | `f989ab14fa7b9fee5b0c389ca0f00989bcb17eb654ff2f8d850ade17aede915f` |
| `sft-rl-math-openmathreasoning` | `u117.part0000.jsonl` | 300,009,029 | `0ad4c27fc1e630343b0ec2692b8f1f95a60867ae5ff95b63f0e81816befe2f0e` |
| `sft-rl-math-openmathreasoning` | `u117.part0001.jsonl` | 211,778,661 | `597eb47ebe76dbf470a1c69179e29ffbaa00ea5fe46543af912cf8a189d0b1e8` |
| `sft-rl-math-openmathreasoning` | `u011.part0000.jsonl` | 300,024,500 | `8cf1cd73672f0ca5bc53f16f8aea0d83dd559096aaf067e5cdaf73c1c57c82f1` |
| `sft-rl-math-openmathreasoning` | `u011.part0001.jsonl` | 212,046,019 | `9c4e47b14143502743b45c597f3be6dd0409df3900e2bfe5986479cadde5bfb0` |
| `sft-rl-math-openmathreasoning` | `u123.part0000.jsonl` | 300,004,573 | `c8b785398d99334deeaa82ed28e5348fb8ead9baf06e99ad482d78c91204d4dc` |
| `sft-rl-math-openmathreasoning` | `u123.part0001.jsonl` | 211,870,055 | `a3230c8be5c53ba05be8feb1746c96bf383d71e66d437441886a52c447fa46bd` |
| `sft-rl-math-openmathreasoning` | `u110.part0000.jsonl` | 300,005,108 | `4bb92009ee5a52523271fb8ff18b8e47e1096f8b1c9322f6dea458ad49701698` |
| `sft-rl-math-openmathreasoning` | `u110.part0001.jsonl` | 211,807,233 | `9c92c356f9280217f62e160c25f075f58f809f5a404a69398a4e13a01a939ff2` |
| `sft-rl-math-openmathreasoning` | `u089.part0000.jsonl` | 300,013,231 | `823281a91af7ff9712aa05fd225679f1c229d3bc71a64d435335cbcd5be36c01` |
| `sft-rl-math-openmathreasoning` | `u089.part0001.jsonl` | 211,610,312 | `d883a55296e6689054c16bdcc0423170377e9e161a82923aaa4ce3f98033c140` |
| `sft-rl-math-openmathreasoning` | `u075.part0000.jsonl` | 300,029,631 | `63d15f074368d2b58b28a6f9c010dd5768083d79f5ea64e73a91c1816db94b00` |
| `sft-rl-math-openmathreasoning` | `u075.part0001.jsonl` | 211,878,970 | `ec3bb1f3cd8d906123b758e609a9118e806e96313deca2f0b735528cba5e3e8d` |
| `sft-rl-math-openmathreasoning` | `u125.part0000.jsonl` | 300,035,789 | `e218b54ea1cbef7c6c95642beb2e498e61c520126804ac19ac3923b0a9e92d07` |
| `sft-rl-math-openmathreasoning` | `u125.part0001.jsonl` | 211,499,339 | `c34a1e697823bb3d0bd179c33d5a742c7cd4f55e87777b38e6558e84af0227b9` |
| `sft-rl-math-openmathreasoning` | `u068.part0000.jsonl` | 300,009,822 | `8265fcb2fb35a2747b313496d42bd31829cf9884f6a17b984f23267d7d025912` |
| `sft-rl-math-openmathreasoning` | `u068.part0001.jsonl` | 211,927,171 | `fde2754201af1062f3aa702757de3d9039fd6ed6c58d43fa8a9da2e292dc12c1` |
| `sft-rl-math-openmathreasoning` | `u000.part0000.jsonl` | 300,011,879 | `b4eb091ba0fe86cf46f0f7d068420f4db12378c1562e7ea7b64c153d15f6c16c` |
| `sft-rl-math-openmathreasoning` | `u000.part0001.jsonl` | 211,228,966 | `de98740cb1a9364e4ca1def0147e5274fd2b63343e6ac8cb03786a88fb2d0704` |
| `sft-rl-math-openmathreasoning` | `u066.part0000.jsonl` | 300,014,961 | `80e457ce6472b285821791f2c4d69f52195f64a68dbdf41124afb812767fa966` |
| `sft-rl-math-openmathreasoning` | `u066.part0001.jsonl` | 211,672,202 | `d01f2564c85ad9ed83befa2ebf257c292f393b2dc3fe85d5c9a21a99ac24a40b` |
| `sft-rl-math-openmathreasoning` | `u023.part0000.jsonl` | 300,001,421 | `fdfa94442af6d06cc1ef2a8f4f64e400183c6890414d1c58de406aea9bda0fbe` |
| `sft-rl-math-openmathreasoning` | `u023.part0001.jsonl` | 211,298,612 | `25e720a1e067ee2cc00b4b9e9aa724db05d3c62dee7b1833af0d0992b56f6bf0` |
| `sft-rl-math-openmathreasoning` | `u013.part0000.jsonl` | 300,025,929 | `29eae2a9bcebddb7e7c9399d89a71b6f1151e8a1cdf015f7769a26023202a3ba` |
| `sft-rl-math-openmathreasoning` | `u013.part0001.jsonl` | 211,381,661 | `a10b3b9ad5e97eb13ba0e638b8cc337efdcdc2bf0d4283b0e98b8a62efb5fef8` |
| `sft-rl-math-openmathreasoning` | `u056.part0000.jsonl` | 300,009,910 | `5a07211c8551fc87d710d3d4fb76c7182fc6a4d461111677e8859e4862240073` |
| `sft-rl-math-openmathreasoning` | `u056.part0001.jsonl` | 211,453,551 | `1f85a7a6f0134b882202a4797db366fa12b9b629f08947aecf49ac0bd5c1a554` |
| `sft-rl-math-openmathreasoning` | `u030.part0000.jsonl` | 300,014,856 | `5e110ce4bd1dade771cdfa7728b550f99792878d822bdb94d360c51db2aebaf0` |
| `sft-rl-math-openmathreasoning` | `u030.part0001.jsonl` | 211,247,512 | `42c1d386c5ba8e1df62b00c879b2cb784413d41a2a60121107d077881fe3c3c4` |
| `sft-rl-math-openmathreasoning` | `u134.part0000.jsonl` | 300,005,610 | `21799c17f3b6efa0f7e46895e05dcee1472bedb188a460ac455f9c5da5987bc1` |
| `sft-rl-math-openmathreasoning` | `u134.part0001.jsonl` | 211,421,953 | `7bd9116c62c2b5025831d7de63b4d2e570d4b0c2bed6c36596c3ddadf4a875d0` |
| `sft-rl-math-openmathreasoning` | `u077.part0000.jsonl` | 300,026,638 | `ddafc61ddcae52d4187c49e2ba09cf84142651a4249954a01e685a2f80a7178c` |
| `sft-rl-math-openmathreasoning` | `u077.part0001.jsonl` | 211,520,358 | `26a3df308f53dd18a604e05d0dec3d2d19d30cb21ac8973fbca14401e6c06ee0` |
| `sft-rl-math-openmathreasoning` | `u059.part0000.jsonl` | 300,012,884 | `002fbf595344686db24b1b24b81a74466ba65ea0a48e24c0265c1c30ce0d4823` |
| `sft-rl-math-openmathreasoning` | `u059.part0001.jsonl` | 211,387,692 | `d6507c46924c857ad9c8970c848afb2c11f63d24b943dd9c97ca4243dab42996` |
| `sft-rl-math-openmathreasoning` | `u012.part0000.jsonl` | 300,009,771 | `0dd60ae60b6768cc696e4c9a3f494556d22cff48d940755ed60b572d89c0c6e4` |
| `sft-rl-math-openmathreasoning` | `u012.part0001.jsonl` | 211,296,862 | `ce445bec266b33e5c63203dcef918b9422783ba2508a3e13edcf59b152caf0f6` |
| `sft-rl-math-openmathreasoning` | `u081.part0000.jsonl` | 300,001,801 | `8bfbb09cd5706cefd4706db5d75136b37461a1de9fd736ce65645aedbc65dcb0` |
| `sft-rl-math-openmathreasoning` | `u081.part0001.jsonl` | 211,274,776 | `2d30236b601e4ba82f76dc007f690031dc7eae4913c3ab4add00466759d89652` |
| `sft-rl-math-openmathreasoning` | `u067.part0000.jsonl` | 300,003,234 | `54bd3e2a68f92ebe931864486d7550764262c58e313a87d0a0ac3f0fd2af108b` |
| `sft-rl-math-openmathreasoning` | `u067.part0001.jsonl` | 210,343,859 | `c86458d0a5af41b926e167122405457a4c274d142817838e9eec2ad38c1a871a` |
| `sft-rl-math-openmathreasoning` | `u113.part0000.jsonl` | 300,008,126 | `30ccac06083654497b597b01868c30693530cb6d3d6adf3806206c6bf10a345e` |
| `sft-rl-math-openmathreasoning` | `u113.part0001.jsonl` | 211,098,680 | `6aff45fd37bbe6c03ad37987ad085a6c80fa6e9b0560fee3131582abd816559f` |
| `sft-rl-math-openmathreasoning` | `u054.part0000.jsonl` | 300,001,573 | `bc3bcefed06e5a89a8c6a950fae654675894347fb674e1f12c7a1a34982596e6` |
| `sft-rl-math-openmathreasoning` | `u054.part0001.jsonl` | 211,017,755 | `c9a8c19ee554c4689697536ba18a061ff06f8923d571fbb82181509278cf8092` |
| `sft-rl-math-openmathreasoning` | `u004.part0000.jsonl` | 300,000,906 | `5efaa7adf8c4531d8b6c11478b4e1c04022d0dbf095f071dc8481f270b67517d` |
| `sft-rl-math-openmathreasoning` | `u004.part0001.jsonl` | 210,815,407 | `d955e66debc397fb4648f5a20a7f5bd3766513c635e1ec861d2a5f8a7bdca791` |
| `sft-rl-math-openmathreasoning` | `u103.part0000.jsonl` | 300,022,532 | `04005f6b9a994204edcb13315db3f12dca52d4f12139d68243a240c929d2eac7` |
| `sft-rl-math-openmathreasoning` | `u103.part0001.jsonl` | 210,490,556 | `2385bccbc30c4793660d0151ee273fd4041444cfcbc63a6009fde533eb991428` |
| `sft-rl-math-openmathreasoning` | `u009.part0000.jsonl` | 300,023,786 | `c1af1ec080e81d678831880c20f27fa5caee95ac47cd64714fe135db7c64f1fa` |
| `sft-rl-math-openmathreasoning` | `u009.part0001.jsonl` | 210,426,066 | `a06d822974c2569c3c80abb6aa15ca074e27c9bf77639a207efa16b10a1be66b` |
| `sft-rl-math-openmathreasoning` | `u021.part0000.jsonl` | 300,012,291 | `afffac21ffe7865a7ca63123234c7123eb2ed5cb0684c2e2ec662b06b1511396` |
| `sft-rl-math-openmathreasoning` | `u021.part0001.jsonl` | 211,003,989 | `9ac68435a9eb2b7d2dfa3f77e19e54383442b981511a8dc091a981326773ce38` |
| `sft-rl-math-openmathreasoning` | `u105.part0000.jsonl` | 300,008,072 | `129444013c40a964d4cb315f7436dce03d64ac9b69fcee40f8cd4dff391e236e` |
| `sft-rl-math-openmathreasoning` | `u105.part0001.jsonl` | 210,658,199 | `ab8ba986c0467ea07ad9cf255c0ff25edcc6601e9143f616266f20791b113ca9` |
| `sft-rl-math-openmathreasoning` | `u137.part0000.jsonl` | 300,009,241 | `44a7edfce18ef7223b97717b363b074d6caca469251e66232da5884b85d8f36b` |
| `sft-rl-math-openmathreasoning` | `u137.part0001.jsonl` | 210,566,630 | `b81b588e1aaa27e9104f5f485c92230554db13d8ccd3c2abc503914d6e76f6a4` |
| `sft-rl-math-openmathreasoning` | `u019.part0000.jsonl` | 300,021,704 | `1b9a6dcdb5b69e8a12a2c2a123029d9eca1b4bb319c1d8fb9492259e9f424da1` |
| `sft-rl-math-openmathreasoning` | `u019.part0001.jsonl` | 210,185,007 | `02472f53da0c3e6bfc3e9e8734075852fd49926a611e3fc12507c4c6536c8806` |
| `sft-rl-math-openmathreasoning` | `u131.part0000.jsonl` | 300,028,913 | `b4b5b85d33b8d5bf27504be6fc68f813f732c5d416d74ee00d1501511561eeb4` |
| `sft-rl-math-openmathreasoning` | `u131.part0001.jsonl` | 210,141,381 | `092497cea6b73509b86bd57f038c46f9d67c8a2b5093e9b0e274910e7cf5910d` |
| `sft-rl-math-openmathreasoning` | `u088.part0000.jsonl` | 300,015,303 | `fcee44051d9e8871a647709f536635688a06b4628e56346cb9b8c54345f2b4c3` |
| `sft-rl-math-openmathreasoning` | `u088.part0001.jsonl` | 209,875,387 | `88e758764e85c5f7bd3ae88eed8d5544d7b83620ed6e99a6d7d6f1f2a337a34c` |
| `sft-rl-math-openmathreasoning` | `u058.part0000.jsonl` | 300,010,975 | `0e89322f5d54900d18a0643a435a25b1f27ff1353f0832b76fdd3e594f0ce2b5` |
| `sft-rl-math-openmathreasoning` | `u058.part0001.jsonl` | 209,304,725 | `20144d15e00e082517a21acc03e63f3070b84981adb81f5d3ae4f82d21078bbc` |
| `sft-rl-math-openmathreasoning` | `u049.part0000.jsonl` | 300,011,478 | `da7f52494324fbca0f305061f732ac44feb3d20c5e062dc45251cf32e5db1f18` |
| `sft-rl-math-openmathreasoning` | `u049.part0001.jsonl` | 207,202,359 | `4be3c207b2c2aae5b32aa0670cb94cc0c4135dcce962972e2a3214dc243e9cea` |
| `sft-stem-code-openthoughts3` | `u003.part0000.jsonl` | 181,978,287 | `77de6fafafd2f2c80e06d33bc5cb41909613d889fed1733688bcfb90cd7356f8` |
| `sft-stem-code-openthoughts3` | `u005.part0000.jsonl` | 179,951,314 | `61b966fb0dcf8c81a40d94f3143371a7543669a38652f1ac0b654bb5202375f8` |
| `sft-stem-code-openthoughts3` | `u017.part0000.jsonl` | 187,750,995 | `fa987c85d2b2554911dc08664c2d47bbd15b9651d791a0877ad6572b1a9913f4` |
| `sft-stem-code-openthoughts3` | `u002.part0000.jsonl` | 183,522,542 | `02860363d35598f7e4362ed270120dd478dd7fdb5e9c5f5cb8e80b8cdcaabbdc` |
| `sft-stem-code-openthoughts3` | `u019.part0000.jsonl` | 186,249,245 | `cadbaacb0fb395c668d15c363530154d9c14139db48f2bacb5e1bfe61d7f6ce8` |
| `sft-stem-code-openthoughts3` | `u024.part0000.jsonl` | 183,370,418 | `3c063420f17512d9295a412717d6bb90981a1823582373084c578a06052f11b9` |
| `sft-stem-code-openthoughts3` | `u004.part0000.jsonl` | 187,089,142 | `be316d8b23bf4b96511ceda3a6c5ee7ad229d0f2aaa481361cf4807125d88c2b` |
| `sft-stem-code-openthoughts3` | `u009.part0000.jsonl` | 183,065,704 | `5f4c0a2f877cc02cb2f7948d7536a8b1aab37973e0b1283b00477fd3bb1a2fd1` |
| `sft-stem-code-openthoughts3` | `u010.part0000.jsonl` | 187,829,340 | `64a6876f25baada6739e9b38f1f2aa7dbcf2b81f2199166c85d94fbb0bb6b4d6` |
| `sft-stem-code-openthoughts3` | `u020.part0000.jsonl` | 184,083,248 | `bfe363eda594def72f3903e9a711383c6986531e89c60f85ff55657a22d7d205` |
| `sft-stem-code-openthoughts3` | `u023.part0000.jsonl` | 190,781,933 | `b59992ac57ba6f07948242edcbe741a72d350367f02e592ba93ad4b26eec45c1` |
| `sft-stem-code-openthoughts3` | `u000.part0000.jsonl` | 186,208,977 | `81ed82c8b1b8b21cbb1baee21820b530ff48cb6c9cdb9ec1d63eea825538f07c` |
| `sft-stem-code-openthoughts3` | `u007.part0000.jsonl` | 186,817,149 | `3f3553f6e92bd0cd62b50b73adcb5ae23eb38f6fe242fcf54150623bd9f40b88` |
| `sft-stem-code-openthoughts3` | `u008.part0000.jsonl` | 181,492,005 | `fa77f0161988eacd5ad658902641cebc0f32924b2d95beb252ce3f2102a8d2bf` |
| `sft-stem-code-openthoughts3` | `u013.part0000.jsonl` | 191,184,696 | `5c48fe9a66897bc96488b0d7e33829851ffa06b1ed15339ecd6364ca58866b31` |
| `sft-stem-code-openthoughts3` | `u015.part0000.jsonl` | 188,079,020 | `e909cf8e6ec1533f14aafa562318348bec90b6977f0902ea795d39f86001f383` |
| `sft-stem-code-openthoughts3` | `u022.part0000.jsonl` | 185,100,592 | `3c9c086f9d302602afcca8c3459cf68dc921f9132094d2ce04168564dfd634a2` |
| `sft-stem-code-openthoughts3` | `u001.part0000.jsonl` | 187,860,252 | `fc893723343f0cda168add0c7263d681fd7fd8d8d5d1c5e1c72869803000489a` |
| `sft-stem-code-openthoughts3` | `u016.part0000.jsonl` | 182,158,069 | `2939bf5d7a87e9854c3bb2cb417d3faaa231f1233baa71ad5ceaf17903b734b4` |
| `sft-stem-code-openthoughts3` | `u021.part0000.jsonl` | 186,471,804 | `934553e4b07839059c5688da720b61cf4c1c9b1afd361f0e6852452b732acb7c` |
| `sft-stem-code-openthoughts3` | `u018.part0000.jsonl` | 182,997,142 | `5f03dc8910904343a6f6ed88bf559c04f73b01c57ab720569e27d71b028faee6` |
| `sft-stem-code-openthoughts3` | `u006.part0000.jsonl` | 185,938,272 | `fb248cb1ec0c647d03ecc32a7326de70e3f899aa0d3e53c8ea053c7be35da9c5` |
| `sft-stem-code-openthoughts3` | `u032.part0000.jsonl` | 142,917,791 | `3bfffd688504e8dff37beb4b50b1456dd5c7be1424cff666b53fdd4584667744` |
| `sft-stem-code-openthoughts3` | `u014.part0000.jsonl` | 182,324,121 | `15d2f2c135b3d0cd15cb0f7996c6c2827268b8991ee45c4b33eac5033b7ee2ed` |
| `sft-stem-code-openthoughts3` | `u030.part0000.jsonl` | 146,550,371 | `6261bfaaf9122e754f6f83e93136392b790172bb8b5957d4743226decd1b5c3e` |
| `sft-stem-code-openthoughts3` | `u012.part0000.jsonl` | 188,851,693 | `62af1dcf7c27514bfc5f328366643d3dcf4378d11f1847b7d0333a848425cea9` |
| `sft-stem-code-openthoughts3` | `u086.part0000.jsonl` | 146,309,531 | `a4de4008e45abf95510569d3c369b0159d482ef99cad4f5c56089105641b7c75` |
| `sft-stem-code-openthoughts3` | `u049.part0000.jsonl` | 147,206,726 | `5d68b73f751ceb0eec0cd6fe3895eb6496bb1611f398299667d42ed59175b653` |
| `sft-stem-code-openthoughts3` | `u070.part0000.jsonl` | 144,020,843 | `cd2a87abcb3b4642999d77e9972d0ed725fc7d5c32e84132794e7143746ff3d1` |
| `sft-stem-code-openthoughts3` | `u053.part0000.jsonl` | 146,190,775 | `04914dae1561da4367efd11fa56726d1f63d75fcde93685ff509e80c0a9561d9` |
| `sft-stem-code-openthoughts3` | `u060.part0000.jsonl` | 145,007,957 | `cc0acc8186a7e68b2f245c03f4227eee60de1fee0b8a200744edefed7e27a9f3` |
| `sft-stem-code-openthoughts3` | `u042.part0000.jsonl` | 142,941,074 | `f0a02e5d4b5c2d8e3d7419a17bd65fb19249ee8e1ba54939596ef07391b186a7` |
| `sft-stem-code-openthoughts3` | `u080.part0000.jsonl` | 142,341,269 | `bd0cd7a2cf5ffb49d4e386b0dd1af1cebb6273813f45c21c0f525bbbf56348c9` |
| `sft-stem-code-openthoughts3` | `u028.part0000.jsonl` | 143,758,302 | `7ed59b0a78cdbcc757b9ff716a65c4eadb6a740e428feb662932e1fb3843c6e4` |
| `sft-stem-code-openthoughts3` | `u043.part0000.jsonl` | 145,461,840 | `03825debb4f72a6e369a15953c53acdde157f145709184d11f1ce4c75f34c26b` |
| `sft-stem-code-openthoughts3` | `u069.part0000.jsonl` | 146,814,630 | `fec281f799072719c2111632dcb618c8b4b4f85b828627c6f7dee55a1187760b` |
| `sft-stem-code-openthoughts3` | `u072.part0000.jsonl` | 142,728,739 | `09a2fcaa9dc6d09e9efb6870751cb038b1dc7ea7b8b239aef9ad1edd7e83f05b` |
| `sft-stem-code-openthoughts3` | `u029.part0000.jsonl` | 145,795,184 | `8512028228f88f079c3e264debc7224e4bea08700cc16b78af1f50e59b2f2561` |
| `sft-stem-code-openthoughts3` | `u065.part0000.jsonl` | 145,980,918 | `43781127566e1b63183cf3735c19ad2f00072436b8a8d624d70ab1143ffef705` |
| `sft-stem-code-openthoughts3` | `u038.part0000.jsonl` | 143,508,052 | `075c864df24b64235c01a35be11e494dad10df03fc6ab5000d17bec3bb3c35a4` |
| `sft-stem-code-openthoughts3` | `u089.part0000.jsonl` | 145,203,696 | `1ecaaee1cae0e244dbfbd44fcebebbe9b3ee823f3b70aedf3fbe446ee74f4587` |
| `sft-stem-code-openthoughts3` | `u054.part0000.jsonl` | 145,992,642 | `e06f715134af296891075401d594f003a3ba558a274ed004e22755554d2cfd5f` |
| `sft-stem-code-openthoughts3` | `u103.part0000.jsonl` | 146,563,174 | `4e7168b8f0eba294934b62217bec19f327bcdda5cf8c5cbab305ee5624ac7f70` |
| `sft-stem-code-openthoughts3` | `u031.part0000.jsonl` | 145,882,242 | `5a8fa588c1fb1e57944d5d90aa9073decdf73e10c1d4d7a6f747d25272419cc8` |
| `sft-stem-code-openthoughts3` | `u082.part0000.jsonl` | 148,487,102 | `4e7bd4e5c9d92bb3f32e7396d2dacb8b14474b85637827cef58af9fbd01e809b` |
| `sft-stem-code-openthoughts3` | `u090.part0000.jsonl` | 146,085,575 | `167ecc918bc3d13177ad47b059eb01b7fd4be93932088d90c8fb2ca48d239f0b` |
| `sft-stem-code-openthoughts3` | `u056.part0000.jsonl` | 147,581,393 | `a22c1624147c35b692a534b4f33ff7b38525ef30763ec909d9ccb4af993fd71d` |
| `sft-stem-code-openthoughts3` | `u058.part0000.jsonl` | 143,441,203 | `5d9023e78872a2d6b1cf07aa5f36064698a041090ffaa6044974876404f70d40` |
| `sft-stem-code-openthoughts3` | `u026.part0000.jsonl` | 141,571,322 | `b48337cd5fa8c34915b96289a2e2eddc2e1eb7ba3c6644f8cd6b573dba06654b` |
| `sft-stem-code-openthoughts3` | `u085.part0000.jsonl` | 149,315,608 | `4790019c6a72444494b9c603ae1f2b7947a36f8d82dbff7fe85b70dc60e19bfd` |
| `sft-stem-code-openthoughts3` | `u061.part0000.jsonl` | 144,007,123 | `17a6b696aaa2bef4b6ca2105bb9cd81cc835db8a1c92925dc8d383537a00abf1` |
| `sft-stem-code-openthoughts3` | `u047.part0000.jsonl` | 145,364,208 | `f8cc96d2682eb6ec74fef413dc9321716cecdbf5f126ca1f1ecf8b1d3a93a9b7` |
| `sft-stem-code-openthoughts3` | `u011.part0000.jsonl` | 189,623,793 | `89b629aa0d5dca70e961323ea977c8947f9f647aa5622b3c97cada0d64b68fc4` |
| `sft-stem-code-openthoughts3` | `u066.part0000.jsonl` | 148,543,747 | `e93a0eb81429801e516a3fc1536c61e419185a4ef664be39d5cc2ecd94dfbae5` |
| `sft-stem-code-openthoughts3` | `u095.part0000.jsonl` | 143,050,154 | `059640cd40806b3ea0f904eaa3e10a603bb24394cb121549259f671bb75b2d35` |
| `sft-stem-code-openthoughts3` | `u039.part0000.jsonl` | 143,116,423 | `3e3bc316a4a93a1883a0cddec55bd92afabb23eb54da653cbbc131e612b1aa3d` |
| `sft-stem-code-openthoughts3` | `u035.part0000.jsonl` | 148,152,370 | `1fc0858d7a4537a93c27745841a19854edf04d3f94bb05950bca2e47f0f512bf` |
| `sft-stem-code-openthoughts3` | `u037.part0000.jsonl` | 145,809,620 | `30339caab7608f5ef8e346d4eea4c5af5b4d5e9b61d631235e56920b1c6aa243` |
| `sft-stem-code-openthoughts3` | `u041.part0000.jsonl` | 145,097,828 | `5e8af92cdfb81d53701eb7dc850e4b0136de533a5f8954731735c55fe99c187a` |
| `sft-stem-code-openthoughts3` | `u079.part0000.jsonl` | 148,756,712 | `c2286377d74eed71922168fa3a12d9c4bc89c2db6a0ff3510d28640099e35044` |
| `sft-stem-code-openthoughts3` | `u073.part0000.jsonl` | 149,079,646 | `6cd17509c66b0f5e4e7813ceda69e6d73d18342c5a3f7dfd27b2b25407929c83` |
| `sft-stem-code-openthoughts3` | `u096.part0000.jsonl` | 146,191,915 | `ef77a9aff71d0bf9ab4489b5803170c998d67a73778546a13c65625138c428ac` |
| `sft-stem-code-openthoughts3` | `u048.part0000.jsonl` | 150,882,141 | `add1fd3dcf49030a05855df54b1aec687132a62505c761de2d18a8735c70d124` |
| `sft-stem-code-openthoughts3` | `u088.part0000.jsonl` | 144,424,674 | `696756c635fa79725879b5b1f346340515b18a5d649ae3c13790c99c52fc91fe` |
| `sft-stem-code-openthoughts3` | `u100.part0000.jsonl` | 144,838,601 | `c360b497f2b13a070cd31c645fd68bc0ad835a01f9701d8228a6ca70cd9c306a` |
| `sft-stem-code-openthoughts3` | `u104.part0000.jsonl` | 145,713,729 | `15b0d017f30a9438ae6effccf49a12f41651e6a67a747f20287e3ca7480b4d09` |
| `sft-stem-code-openthoughts3` | `u025.part0000.jsonl` | 148,920,664 | `d76d9a264339fa84bb70351bff1a61a3e0d654187f14e984b2fc067b9e70a727` |
| `sft-stem-code-openthoughts3` | `u034.part0000.jsonl` | 147,902,122 | `639f7068076b2074212b60b6834cfdfbf723742393646ce610dc6a95c7e1191d` |
| `sft-stem-code-openthoughts3` | `u087.part0000.jsonl` | 148,117,135 | `d7db6887aa8b323513b91c8d6afe58765ac5594d3c4043808effef3e2d9d993d` |
| `sft-stem-code-openthoughts3` | `u099.part0000.jsonl` | 148,467,191 | `a47a5cdbd829770676754b3c77b5db723d4f0e2a4580e2f7de5d6b5a0f404a7a` |
| `sft-stem-code-openthoughts3` | `u101.part0000.jsonl` | 148,150,877 | `ed1788508e7e93ef617cbdeb766a033d80c56693a1727e50559da880c3fbcdcd` |
| `sft-stem-code-openthoughts3` | `u083.part0000.jsonl` | 146,703,498 | `224813e8c29f7cdaada90b6a07a6b2c4f9684edf83950fd71370fbfe64593025` |
| `sft-stem-code-openthoughts3` | `u109.part0000.jsonl` | 144,887,109 | `8f42fa43e994426702928ff57b24ca8aa08b0bd4b9e32150e3e1ba720c13426b` |
| `sft-stem-code-openthoughts3` | `u055.part0000.jsonl` | 145,108,077 | `d31bd6c52ac22636b4526183cb85843dbb534506f136938920fe5efd88b6ab0a` |
| `sft-stem-code-openthoughts3` | `u107.part0000.jsonl` | 145,223,376 | `bf37446cdda455b3cca07fb0d4e234859a4386ab2a8a1e5cfb55b05c6da74416` |
| `sft-stem-code-openthoughts3` | `u068.part0000.jsonl` | 149,435,562 | `7e3ae6a99ba7af79da71fd105841f1e7b8ed3b05766b64ec768358d2babfa7fd` |
| `sft-stem-code-openthoughts3` | `u077.part0000.jsonl` | 145,719,987 | `8ed654525e8a6248c16d88db595c27f96b9fa4c957cd58fc01cfbc8b8111efc6` |
| `sft-stem-code-openthoughts3` | `u033.part0000.jsonl` | 143,871,666 | `f5dd773499679c04f8b81e62b86b5914bd8773820925b8f5a8e2132d77d3c840` |
| `sft-stem-code-openthoughts3` | `u050.part0000.jsonl` | 145,358,101 | `d623770fabbfddd1cead534f751e656af66de5a42001b8b1832b70a2febfb05c` |
| `sft-stem-code-openthoughts3` | `u052.part0000.jsonl` | 145,180,681 | `6d60a7be42fce5e0e7128c03c684d8cc9ec134095b3df8940bb86ae774903b46` |
| `sft-stem-code-openthoughts3` | `u092.part0000.jsonl` | 145,163,356 | `23a7eaca02e4f93204510e9ef3d8b0929ebcba5fb69d4d57386b23dd9c26df59` |
| `sft-stem-code-openthoughts3` | `u051.part0000.jsonl` | 142,465,566 | `16685ab74780bdd9bd26c950c797d417fa851746b2c05d1fba1a7d7a2f713339` |
| `sft-stem-code-openthoughts3` | `u091.part0000.jsonl` | 149,785,466 | `5439ebd33999885c571b98503cd82c8d47c4905f8f2a2e7930ad721c907242b8` |
| `sft-stem-code-openthoughts3` | `u105.part0000.jsonl` | 148,351,250 | `7903f5d6ddda840dafac799e89714e77a714fbbcc904e2b5b97a2d7163be8c08` |
| `sft-stem-code-openthoughts3` | `u064.part0000.jsonl` | 144,842,004 | `70d51f9a08c78eb74aafe0df7491832567e5c87fc78a9a390a5c0f1e283f5ba6` |
| `sft-stem-code-openthoughts3` | `u076.part0000.jsonl` | 143,506,999 | `402b08e57775b8c4772ab3e00455fd409e85e5fee49409d2949336da24f15111` |
| `sft-stem-code-openthoughts3` | `u078.part0000.jsonl` | 146,202,972 | `3cddd07f0ca0add87b22deb03875f2df5323f75016dfe677fd530fea42cff415` |
| `sft-stem-code-openthoughts3` | `u027.part0000.jsonl` | 143,397,985 | `4537d21308eddda29c93dd58d97dc471b9dcfb1963860c8621661c47e9d6bf85` |
| `sft-stem-code-openthoughts3` | `u036.part0000.jsonl` | 142,303,712 | `fff437d48f5aee93de6163c234d394a484e187cdd09cba6f72f6dbb916806cbc` |
| `sft-stem-code-openthoughts3` | `u044.part0000.jsonl` | 146,928,400 | `234552f007144371a52c46cc2564a20ee0463c71646e565df1d80ad23f3321a0` |
| `sft-stem-code-openthoughts3` | `u098.part0000.jsonl` | 144,269,824 | `01843776659000d648d80f5e3e1c070d94321133ee198d7264acea73af4520a2` |
| `sft-stem-code-openthoughts3` | `u046.part0000.jsonl` | 145,298,796 | `25eef1f29344df50734ca470dcfc26b9a55e2ebfde26581aba5507686d97fb34` |
| `sft-stem-code-openthoughts3` | `u075.part0000.jsonl` | 150,485,844 | `d248773eb29b33fbbde059f2a67ed595a1cb09d4934ce0129549767070d60494` |
| `sft-stem-code-openthoughts3` | `u094.part0000.jsonl` | 146,737,416 | `61bc52077cdd7bcae9d2045a0cd55dc92e938f35a9d61959f4ea6c9fa8204160` |
| `sft-stem-code-openthoughts3` | `u106.part0000.jsonl` | 148,572,069 | `d1cf9a3fbd8e19f9d421424213bde09a00f0ea9c8a6708613ed6dbc65fc828a2` |
| `sft-stem-code-openthoughts3` | `u063.part0000.jsonl` | 150,195,068 | `f49462f53b9ba8a9fa7d5456b4beafc070a82f234df5436d877cc0fd36cbea3b` |
| `sft-stem-code-openthoughts3` | `u057.part0000.jsonl` | 146,083,717 | `bd04a3eb1869a82fa009428ae624fd10190f376a6a0769e365c63de9fd1b37f9` |
| `sft-stem-code-openthoughts3` | `u093.part0000.jsonl` | 146,522,067 | `2dc8ce71ce0d9436e0186f7e3d7668f3c80b06e46f9001c97421dbf972f11702` |
| `sft-stem-code-openthoughts3` | `u040.part0000.jsonl` | 147,530,386 | `7567e02bd6f1d9a2a0f45f5703bbeb34a282e55b0ad4f4b2353f175dcf052b1b` |
| `sft-stem-code-openthoughts3` | `u059.part0000.jsonl` | 147,200,090 | `0d6a54b1153c0b4850f170c6a346b8b2da20dc431fc4d4764bb5a6e1bc02f26a` |
| `sft-stem-code-openthoughts3` | `u081.part0000.jsonl` | 148,205,525 | `3fdacd63c7bb77364405559c449a819b86b18c101207899df11af877ec5370dd` |
| `sft-stem-code-openthoughts3` | `u045.part0000.jsonl` | 144,841,512 | `44ab5346e065c4f570c8c107aa8c500e332dcc8ac142d6c3551c20ac05c2695c` |
| `sft-stem-code-openthoughts3` | `u067.part0000.jsonl` | 144,575,421 | `8193c45c70f0a02a02a253ab1aaaec33f6a1167db68ceb399d1cf46f7da8386d` |
| `sft-stem-code-openthoughts3` | `u084.part0000.jsonl` | 143,679,432 | `520315e6b493a2f3fdfc1aac2d22e6448bd1ead6d228d4c70f8c93a7f110a08b` |
| `sft-stem-code-openthoughts3` | `u108.part0000.jsonl` | 147,456,157 | `31f005b1a60716067703e893bd7207be4b5474c63167d0433283d891f7d563ad` |
| `sft-stem-code-openthoughts3` | `u062.part0000.jsonl` | 146,165,599 | `ee4f49d702527d42bee61c972f4b45b2cba0447c3a3e7d71765de0fa7f672878` |
| `sft-stem-code-openthoughts3` | `u074.part0000.jsonl` | 147,209,452 | `5942c45a3c4d347f162c578ff08987ab0ebf274d91c362eda982706a94ec5689` |
| `sft-stem-code-openthoughts3` | `u097.part0000.jsonl` | 145,779,221 | `a94240998a0410d70163f237747a1d5e95b5469db39edd4185dd2ba9410a4303` |
| `sft-stem-code-openthoughts3` | `u102.part0000.jsonl` | 143,870,441 | `22eed1e8b58fe1617ef55c42a2eda3bceed77407f1cc8510fac836938ad74107` |
| `sft-stem-code-openthoughts3` | `u071.part0000.jsonl` | 150,395,960 | `07d895bf15a4d25df6a790e88cbc9673ec62e0ff9f2de577b7f37f4080a1924d` |
| `sft-stem-code-openthoughts3` | `u116.part0000.jsonl` | 265,493,867 | `b0e8a91024accce9f72014e9cfc65ee1670ab4989ec886fd8e9272f81df8f67f` |
| `sft-stem-code-openthoughts3` | `u118.part0000.jsonl` | 259,430,397 | `85383c91bc8ff2984d9f6db804cac891eb703cfc1abcedc19e58a1302d5f38da` |
| `sft-stem-code-openthoughts3` | `u113.part0000.jsonl` | 260,321,537 | `2a4a622aa95579f97fcfbf2b35ec4d1a80dc94a86c8ff6b5b722b24570bb3cea` |
| `sft-stem-code-openthoughts3` | `u110.part0000.jsonl` | 261,260,853 | `c8db9eeb75c225aa95540610053d24b338bbd0790b7034ab5348e903111d98f2` |
| `sft-stem-code-openthoughts3` | `u111.part0000.jsonl` | 260,187,955 | `c336454ac8fff3ce6e27846f18c63f47d9305641038b7f649db6f57de0b210f3` |
| `sft-stem-code-openthoughts3` | `u114.part0000.jsonl` | 260,301,391 | `eccf21971f996eb5c5dbd0c8415b7503bded24af2ef75376d1dae3ae47a11355` |
| `sft-stem-code-openthoughts3` | `u115.part0000.jsonl` | 259,768,184 | `31470c851560af4aecd644d4ff063d74cf3a70266c7a71f06973187153a7f1be` |
| `sft-stem-code-openthoughts3` | `u119.part0000.jsonl` | 259,834,946 | `76e9bd90d56a667268f9d84438f1ad2834886a484ec0debf6ce3b82c49c32b66` |
| `sft-stem-code-openthoughts3` | `u117.part0000.jsonl` | 260,902,820 | `4699921b2b4702c625394c65c2753cacc5fe42adb5149391f2427002be2628dd` |
| `sft-stem-code-openthoughts3` | `u112.part0000.jsonl` | 260,814,905 | `66d4fd88dd0cfe1585028292b60ce00b421d7f2ff153e37d073fc5647651339d` |

```
python teams/10-post-training/sft/decontam_run.py --set <set-id> --input <set>.jsonl --out-dir decontam_out --fingerprint-version v32
python teams/10-post-training/sft/decontam_report.py --records decontam_out --out teams/10-post-training/sft/decontam_report_v32.md --sets <set-id> ... --fingerprint-version v32
```

## 7. Sets not run yet

None: every set of the mix was run.

## 8. What this check does not cover

- **Benchmarks outside the set.** This fingerprint set holds 39 benchmark entries: `aime_2024`, `aime_2025`, `arc_challenge`, `arc_easy`, `bbh`, `belebele`, `bfcl_v3`, `codeforces`, `flores200`, `gaia`, `gpqa_diamond`, `gsm8k`, `heldout_g5_v1`, `hle`, `humaneval`, `humanevalplus`, `in22_conv`, `in22_gen`, `include`, `indic_sentiment`, `indic_xparaphrase`, `indicgenbench_crosssum`, `indicgenbench_xorqa`, `indicgenbench_xquad`, `indicqa`, `livecodebench`, `longbench_v2`, `math`, `mbpp`, `mbppplus`, `milu`, `mmlu`, `mmlu_pro`, `musr`, `swe_bench_live`, `swe_bench_pro`, `swe_bench_verified`, `terminal_bench_2`, `truthfulqa`.
  It has no entry for HellaSwag, which Team 9's harnesses run (eval firewall, section 5, known gap), so a clean result says nothing about them.
- **Paraphrase.** The check finds copied runs of words. A reworded or translated item is not found.
- **Other rows of a set.** Only the rows that were run are covered. A set that was sampled (for example the first rows of a split) is not cleared as a whole.
- **Frozen tokenizer.** The check reads the rendered `text`, so it does not depend on the tokenizer. The effort tiers of the rows do: `sft/convert.py` counts them with the tokenizer given by `--tokenizer`, and without one it records an estimate (UTF-8 bytes / 4) in the manifest. The tokenizer is frozen: p1536, `teams/03-tokenizer/release/tokenizer.json` on main (#1292), sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`.
- **A rerun is needed** when Team 9 publishes a new fingerprint set (a different set_sha256), and for any set whose rows change.

