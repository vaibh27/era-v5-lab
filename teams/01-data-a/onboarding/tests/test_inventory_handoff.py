"""Ownership, eligibility and ranking remain distinct from acceptance."""
import csv
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import inventory_handoff as handoff
import inventory_intake as intake


def read(path):
    return list(csv.DictReader(path.open()))


def test_pin_ownership_and_eligibility(tmp_path):
    raw = handoff.SNAPSHOT.read_bytes()
    assert len(handoff.inventory(raw)) == 81
    assert handoff.inventory(raw.replace(b'\n', b'\r\n')) == handoff.inventory(raw)
    with pytest.raises(ValueError, match='pinned'):
        handoff.inventory(raw.replace(b'PG-19', b'PG-20'))
    handoff.handoff(tmp_path / 'handoff')
    queue = read(tmp_path / 'handoff/ownership_queue.csv')
    non_indic = read(tmp_path / 'handoff/data_a_source_candidates.csv')
    eligible = read(tmp_path / 'handoff/eligible_source_v2_candidates.csv')
    held = read(tmp_path / 'handoff/held_post_training.csv')
    ranked = read(tmp_path / 'handoff/ranked_execution_queue.csv')
    summary = json.loads((tmp_path / 'handoff/summary.json').read_text())
    assert summary['upstream_inventory_sha256'] == 'a12535dfa861fa4b2ec69d34d921d140330483e9013fa129a964cfdb1365c6b1'
    assert summary['upstream_inventory_sha256'] != summary['inventory_sha256']
    assert len(queue) == 81 and len(non_indic) == 49 and len(eligible) == 42 and len(held) == 7
    assert sum(r['owner'].startswith('Data B') for r in queue) == 32
    assert sum(r['new_non_indic'] == 'True' for r in non_indic) == 14
    assert sum('OpenThoughts3' in r['dataset'] for r in held) == 3
    assert not ({intake.identity(r) for r in eligible} & {intake.identity(r) for r in held})
    assert all(r['pretraining_execution_candidate'] == 'False' for r in held)
    assert len(ranked) == 21 and sum(r['new_non_indic'] == 'True' for r in ranked) == 5
    assert summary['ranked_new_to_b2_datasets'] == 4
    assert [r['b2_rank'] for r in ranked] == [str(i) for i in range(1, 18)] + ['after access'] * 4
    assert ranked[2]['dataset'] == 'OpenCodeReasoning-2'
    assert all(r['accepted'] == 'False' and r['f2_status'].startswith('ADOPTION_PENDING') for r in queue)
    with pytest.raises(ValueError, match='fresh'):
        handoff.handoff(tmp_path / 'handoff')


def test_rank_pin_and_cross_file_consistency():
    raw = intake.RANKING_FILE.read_bytes()
    assert len(intake.ranking(raw)) == 21
    with pytest.raises(ValueError, match='pinned'):
        intake.ranking(raw.replace(b'86.000', b'99.000'))
    rows = intake.inventory()
    rows[0] = dict(rows[0], pretraining_use='held')
    with pytest.raises(ValueError, match='held'):
        intake.ranking(rows=rows)
    rows = intake.inventory()
    rows[0] = dict(rows[0], lab_rule_1='stale licence claim')
    with pytest.raises(ValueError, match='disagree'):
        intake.ranking(rows=rows)


def test_intake_matches_merged_supply():
    supply = ROOT.parent / 'supply'
    for snapshot, merged in [(intake.CURRENT_INVENTORY_FILE, 'new_sources_preliminary.csv'),
                             (intake.RANKING_FILE, 'b2_candidates.csv')]:
        assert snapshot.read_bytes().replace(b'\r\n', b'\n') == (supply / merged).read_bytes().replace(b'\r\n', b'\n')


@pytest.mark.parametrize('row', [r for r in intake.inventory() if r['pretraining_use'].startswith('held')],
                         ids=lambda r: r['dataset'])
def test_held_sources_cannot_read_or_convert(tmp_path, monkeypatch, row):
    import batch_onboarding as batch
    import stratified_sampling as sampling
    from test_batch_onboarding import unit_catalog
    def forbid(*args, **kwargs):
        raise AssertionError('held source attempted acquisition')
    monkeypatch.setattr(batch, 'remote_rows', forbid)
    monkeypatch.setattr(sampling, 'RangeFile', forbid)
    catalog = unit_catalog()
    source = catalog['sources'][0]
    source.update(hub_id=row['hub_id'], dataset=row['dataset'], pretraining_use='eligible')
    pack = source['packs'][0]
    pack['asset_paths'] = ['train/a.parquet', 'train/b.parquet']
    file = tmp_path / 'catalog.json'
    batch.save_json(file, catalog)
    summary = batch.run(file, tmp_path / 'batch', tmp_path / 'evidence', limit=2)
    assert summary['pack_statuses'] == {'blocked': 1}
    with pytest.raises(batch.AdapterError, match='held'):
        batch.execute_pack(source, pack, tmp_path / 'direct', None, 2, 1024, None)
    with pytest.raises(batch.AdapterError, match='held'):
        batch.execute_record_template(source, pack, tmp_path / 'template', None, 2, 1024, None, None)
    with pytest.raises(batch.AdapterError, match='held'):
        sampling.run(file, pack['pack_id'], tmp_path / 'sample', tmp_path / 'sample-evidence', seed=974)
    # The lower-level local converter is also gated before file/schema handling.
    with pytest.raises(batch.b2.OnboardingError, match='held'):
        batch.b2.convert({'source_id': row['hub_id']}, tmp_path / 'missing.parquet', 'a' * 64,
                         tmp_path / 'converted', fmt='parquet', split='train', limit=2, part_rows=2)
    assert not (tmp_path / 'sample').exists() and not (tmp_path / 'direct').exists()


def test_explicit_stage_labels_and_legacy_catalogs():
    assert intake.pretraining_blocker({'hub_id': 'owner/new', 'pretraining_use': 'held'})
    assert intake.pretraining_blocker({'hub_id': 'owner/new', 'pretraining_use': 'eligible but not reviewed'})
    assert intake.pretraining_blocker({'hub_id': 'owner/new'}, {'pretraining_use': 'reference only'})
    assert intake.pretraining_blocker({'hub_id': 'open-thoughts/OpenThoughts3-1.2M', 'dataset': 'OpenThoughts3-1.2M'})
    assert intake.pretraining_blocker({'hub_id': 'NVIDIA/OPENMATHREASONING', 'pretraining_use': 'eligible'})
    assert intake.pretraining_blocker({'hub_id': 'HuggingFaceTB/finemath'}) is None


def test_provider_card_placeholders_stay_out_of_measured_supply(tmp_path):
    handoff.handoff(tmp_path / 'handoff')
    cards = read(tmp_path / 'handoff/gated_card_metadata.csv')
    ranks = read(tmp_path / 'handoff/ranked_execution_queue.csv')
    assert len(cards) == 6 and len({r['hub_id'] for r in cards}) == 3
    assert all(r['provider_card_tokens_claim'] and not r['p1536_tokens_B_claim'] for r in cards)
    assert all(r['access'] == 'gated-manual' and not r['rank_net_new_tokens_B'] for r in cards)
    assert all('Qwen/DeepSeek' in r['terms_review_status'] and 'PENDING' in r['terms_review_status'] for r in cards)
    assert all(r['accepted'] == 'False' and 'NVIDIA tokenizer' in r['token_count_basis'] for r in cards)
    card_keys = {intake.identity(r) for r in cards}
    assert all(r['b2_rank'] == 'after access' for r in ranks if intake.identity(r) in card_keys)


def test_current_intake_preserves_historical_replay_and_checks_its_pin():
    historical = {intake.identity(r): r for r in intake.inventory()}
    current = {intake.identity(r): r for r in intake.current_rows()}
    assert current.keys() == historical.keys()
    key = next(k for k in current if k[0] == 'bigcode/the-stack-v2-dedup')
    assert not historical[key]['revision']
    assert current[key]['revision'].startswith('611ef38f')
    with pytest.raises(ValueError, match='pinned'):
        intake.pinned_rows(intake.CURRENT_INVENTORY_FILE.read_bytes().replace(b'611ef38f', b'00000000'),
                           intake.CURRENT_INVENTORY_BLOB)
