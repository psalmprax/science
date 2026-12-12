import pytest

from apedp_dyn.discovery_l2.counterfactual_memory import make_receipt, verify_receipt


def receipt():
    return make_receipt(dataset_digest="a"*64, revision="b"*40, cpu_seconds=0.1,
                        report={"schema": "apedp.conditioning-diagnostic/v1",
                                "scope": "DEVELOPMENT_IN_SAMPLE", "promotion": None})


def test_receipt_integrity():
    r = receipt()
    assert verify_receipt(r)
    assert r == receipt()
    assert r["payload"]["provenance_verified"] is False
    r["payload"]["cpu_seconds"] = 2
    assert not verify_receipt(r)


def test_reject_promotion():
    with pytest.raises(ValueError):
        make_receipt(dataset_digest="a"*64, revision="b"*40, cpu_seconds=0,
                     report={"schema": "apedp.conditioning-diagnostic/v1",
                             "scope": "DEVELOPMENT_IN_SAMPLE", "promotion": "law"})
