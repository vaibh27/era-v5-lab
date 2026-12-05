"""The KAS v2 smoke model behind Team 7's restart test (Lab 5, T2 of teams/04-ke2/lab5_evidence.md).

Team 7's jobs/restart_test/restart_test.py takes --model-factory kas_v2_model:factory and builds this model in
place of Team 5's week-1 tiny MoE: Team 5's week-2 LanguageModel from configs/arms/kas_v2_smoke.yaml
(head_mode kas_v2, Muon on every 2D matrix and AdamW on the 1D rest, no MTP head, fp32), with the byte table and
tokenizer Team 5 kept under jobs/evidence/, and Team 5's own training loss (train_week2.scored_ntp_loss) and
checkpoint probe (week2.kas_v2.checkpoint_probe). Everything else is Team 7's, unchanged: the seeded token stream
and its batch data ID, the Checkpointer, the SIGKILL, the supervisor and the per-step comparison.

The factory contract (restart_test.py --model-factory): factory(cfg, device, optim, muon_lr) returns an object with
    model        the nn.Module, on `device`, in training mode
    optims       a tuple of torch optimizers (the Checkpointer saves them as one optimizer state)
    losses       losses(model, tokens) -> (ntp, mtp) for one [batch, seq] token batch of Team 7's stream
    probe        probe(model) -> float, the checkpoint probe loss (must not consume training RNG)
    code_paths   files whose content changes the numbers (Team 7's code_sha256 in the checkpoint manifest): this
                 module, the KAS config and every YAML week2.config.load_runtime merges for it (kas_v2_smoke.yaml,
                 t1.yaml, runtime.yaml), Team 5's trainer and week2 modules. The Checkpointer's config_sha256 is
                 the tiny MoE's YAML, so the KAS config has to be in here (Team 7's review of #1197, item 1).
    frozen_keys  state_dict keys that must never change between save and restore
"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[2]
HARNESS = TEAMS / "05-architecture" / "harness"
CONFIGS = TEAMS / "05-architecture" / "configs"
CONFIG = CONFIGS / "arms" / "kas_v2_smoke.yaml"
RUNTIME = CONFIGS / "runtime.yaml"           # Team 5's runtime baseline, merged into every arm by load_runtime
INPUTS = TEAMS / "05-architecture" / "jobs" / "evidence" / "2026-11-15-rotation-attn4-seed1239" / "inputs"
TOKENIZER = INPUTS / "tokenizer_v0.json"
BYTE_TABLE = INPUTS / "raw_table_P32.npz"
# The same frozen keys train_week2.py gives the Checkpointer for a kas_v2 model.
FROZEN_KEYS = ("embedding.rows", "embedding.lengths", "codec.G", "codec.Phi")


def config_chain(path=CONFIG):
    """The YAML files week2.config.load_runtime reads to resolve `path`: the arm file, then each `inherit:` parent up
    to the lead profile (t1/t2/t3 in configs/arms), where load_runtime stops (the G6 base.yaml that t1.yaml names is
    not loaded: "g6_inheritance: not loaded"), then runtime.yaml. A change to any of them changes the resolved model,
    so all of them go into the Checkpointer's code_sha256."""
    chain, p = [], Path(path).resolve()
    while True:
        chain.append(p)
        if p.parent == CONFIG.parent and p.stem in ("t1", "t2", "t3"):
            break
        found = re.search(r"^inherit:\s*(\S+)", p.read_text(), re.M)
        if not found:
            break
        p = (p.parent / found.group(1)).resolve()
    return (*chain, RUNTIME)


CODE_PATHS = (HERE / "kas_v2_model.py", *config_chain(), HARNESS / "train_week2.py",
              *sorted((HARNESS / "week2").glob("*.py")))
NAME = "Team 05 week-2 LanguageModel, head_mode kas_v2 (configs/arms/kas_v2_smoke.yaml)"


def _harness():
    if str(HARNESS) not in sys.path:
        sys.path.insert(0, str(HARNESS))


def load_config():
    """kas_v2_smoke.yaml resolved the way train_week2.py --smoke --device cpu resolves it (fp32, no resolution file)."""
    _harness()
    import train_week2
    from week2.config import load_runtime, validate

    cfg = train_week2.resolve_run_config(load_runtime(CONFIG), None, True)
    cfg["run"]["dtype"] = "fp32"
    errors = validate(cfg)
    if errors:
        raise ValueError("kas_v2_smoke.yaml: " + "; ".join(errors))
    return cfg


def factory(cfg, device, optim, muon_lr):
    """restart_test.py --model-factory kas_v2_model:factory. `cfg` is Team 7's stream config (unused here)."""
    del cfg
    run_cfg = load_config()
    name = run_cfg["optim"]["name"]
    if optim != name:
        raise SystemExit(f"kas_v2_model: {CONFIG.name} trains with {name}; run restart_test.py with --optim {name}")
    if name == "muon" and float(muon_lr) != float(run_cfg["optim"]["muon_lr"]):
        raise SystemExit(f"kas_v2_model: {CONFIG.name} sets optim.muon_lr {run_cfg['optim']['muon_lr']}; "
                         f"--muon-lr {muon_lr} would change it")
    _harness()
    from train_week2 import scored_ntp_loss
    from week2.artifacts import Artifacts
    from week2.kas_v2 import checkpoint_probe
    from week2.model import LanguageModel
    from week2.optim import build_optimizer

    artifacts = Artifacts(TOKENIZER, BYTE_TABLE)
    model = LanguageModel(run_cfg["model"], artifacts.bytes, artifacts.lengths).to(device)
    model.train()
    optimizer = build_optimizer(model, run_cfg["optim"])     # Muon (2D) + AdamW (1D), chosen by shape
    optims = tuple(o for _, o in optimizer.named)
    block = int(run_cfg["model"]["block_size"])

    def losses(m, tokens):
        """Team 5's next-token loss over every position of the batch; the smoke config has no MTP head (mtp 0)."""
        tokens = tokens.long()[:, : block + 1]
        x, y = tokens[:, :-1], tokens[:, 1:]
        ntp = scored_ntp_loss(m, x, y) / y.numel()
        return ntp, ntp.new_zeros(())

    return SimpleNamespace(model=model, optims=optims, losses=losses, probe=checkpoint_probe,
                           code_paths=tuple(str(p) for p in CODE_PATHS), frozen_keys=FROZEN_KEYS, name=NAME,
                           config=run_cfg, artifacts=artifacts)
