from src.verification import verify_historical_fits


def test_packaged_historical_artifacts_and_checkpoints():
    assert set(verify_historical_fits()) == {"original_ann", "original_snn"}
