"""
tests/test_data.py - automatic checks for Role 1's data pipeline
================================================================

Run from the repo folder:
    python -m pytest tests/test_data.py

Each test below checks one promise that data.py makes to the rest of the team.
If a test fails, the message tells you which promise was broken.

The "full" test needs the downloaded MIT-BIH data. If it is not there yet, that
test is skipped (not failed). The "sample" test always runs, because the small
sample is stored in the repo.
"""
import sys
from pathlib import Path

import pytest
import torch

# Make "import data" work even when pytest is started from another folder.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import data  # noqa: E402  (import after the path tweak above)

# Is the full dataset available on this computer?
HAS_FULL = (REPO / "data" / "mitdb" / "100.hea").exists() or \
    (REPO / "data" / "processed" / "v1_full" / "windows.npz").exists()


def test_split_has_no_leakage():
    """No recording (and no patient) appears in two splits; all 48 records are accounted for."""
    data.check_split()


def test_label_sets_do_not_overlap():
    """A beat code can never be both 'normal' and 'abnormal'."""
    assert not data.NORMAL_SYMBOLS & data.ABNORMAL_SYMBOLS


@pytest.mark.parametrize("mode", ["sample", "full"])
def test_batch_matches_the_team_contract(mode):
    """Batches have exactly the format agreed on slide 2, and the IDs are consistent."""
    if mode == "full" and not HAS_FULL:
        pytest.skip("full MIT-BIH not downloaded (run: python data.py --download --prepare)")

    cfg = {"mode": mode}
    train, val, test = data.get_loaders(cfg)
    batch = next(iter(train))

    # Shapes and types that every model relies on.
    assert batch["x"].dtype == torch.float32 and batch["x"].shape[1:] == (1, 256)
    assert batch["y"].dtype == torch.int64 and batch["y"].ndim == 1
    assert batch["sample_index"].dtype == torch.int64
    assert set(batch["y"].unique().tolist()) <= {0, 1}

    # Every beat_id must be "record:sample", matching the other two ID fields,
    # so a prediction can always be traced back to its place in the recording.
    assert all(b == f"{r}:{s}" for b, r, s in
               zip(batch["beat_id"], batch["record_id"], batch["sample_index"].tolist()))

    # fit() needs two positive training counts: [normal, abnormal].
    counts = data.get_class_counts(cfg)
    assert len(counts) == 2 and min(counts) > 0

    if mode == "full":
        # Walk through every batch and confirm no recording shows up in two splits.
        records = {split: {r for b in loader for r in b["record_id"]}
                   for split, loader in (("train", train), ("val", val), ("test", test))}
        assert not (records["train"] & records["val"] or records["train"] & records["test"]
                    or records["val"] & records["test"])
    else:
        # The sample is training data only.
        assert val is None and test is None
