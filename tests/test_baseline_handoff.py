from pathlib import Path

from scripts.verify_baseline_handoff import matches_hash, read_json


def test_packaged_baseline_artifacts_match_manifest():
    handoff = Path(__file__).resolve().parents[1] / 'results' / 'role3'
    for name, expected in read_json(handoff / 'artifact_sha256.json').items():
        path = handoff / name
        assert path.is_file(), f'Missing baseline artifact: {name}'
        assert matches_hash(path, expected), f'Changed baseline artifact: {name}'
