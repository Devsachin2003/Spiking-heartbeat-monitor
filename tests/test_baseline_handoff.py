from src.checkpoints import CONTROLS, PRINCIPAL
from src.verification import verify_artifacts, verify_evidence


def test_packaged_checkpoints_and_evidence():
    fits = verify_artifacts()
    assert set(fits["principal_checkpoint_sha256"]) == set(PRINCIPAL)
    assert set(fits["reference_checkpoint_sha256"]) == set((*PRINCIPAL, *CONTROLS))
    assert verify_evidence()["verified_comparison_cells"] == 36
