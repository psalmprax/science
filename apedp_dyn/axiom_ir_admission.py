"""Cross-repo admission of phase-only substitutions: prove full consumer region.

A standalone phase artifact is never a substitute for an arbitrary-target
multiplication contract. The source consumer must be explicitly supplied,
hash-pinned by the caller, and exactly replayed on the same interface as the
candidate. No assertion of global decoder equivalence follows.
"""
from .axiom_ir_certificate import (
    ANF,
    RegionResources,
    Wires,
    _digest,
    _execute,
    _integer,
    _seq,
    verify_phase,
)


def _region(obj: object, width: int) -> tuple[Wires, ANF, RegionResources]:
    if not isinstance(obj, dict) or set(obj) != {"scratch_slots", "gates"}:
        raise ValueError("explicit region gates and scratch slots required")
    if not _integer(obj["scratch_slots"], 0, 128):
        raise ValueError("scratch range")
    # Dirty external state must be declared in the common interface. Scratch
    # borrow identity across differently ordered allocator events is not yet a
    # proved composition rule, so internal ALLOC_DIRTY fails closed.
    if not _seq(obj["gates"]) or any(_seq(g) and g and g[0] == "ALLOC_DIRTY" for g in obj["gates"]):
        raise ValueError("dirty state must be explicit in common interface")
    return _execute(width, obj["gates"], obj["scratch_slots"])


def verify_phase_consumer(packet: object, *, expected_source_sha256: str) -> dict[str, object]:
    """Return local exact equivalence or fail closed.

    The expected source digest must be obtained from an independently trusted
    source. The packet's own hash is insufficient. Physical width accounting
    here is regional, including all touched scratch slots, not a global schedule.
    Only exact permutation/phase gates and restored scratch are admitted.
    """
    required = {"schema", "interface_width", "source", "source_sha256",
                "phase_artifact", "phase_artifact_sha256", "placement",
                "prefix", "suffix", "scratch_slots"}
    if not isinstance(packet, dict) or set(packet) != required:
        raise ValueError("complete consumer proof required")
    if packet["schema"] != "axiom.ir.phase-consumer-admission/v1":
        raise ValueError("unknown admission schema")
    width = packet["interface_width"]
    if not _integer(width, 1, 128):
        raise ValueError("interface width")
    # Include the interface size in the pin, so the clean/dirty boundary cannot
    # be moved by a producer while retaining a valid source-region hash.
    source = packet["source"]
    digest = _digest({"interface_width": width, "source": source})
    if digest != packet["source_sha256"] or digest != expected_source_sha256:
        raise ValueError("source-region provenance mismatch")
    phase_artifact = packet["phase_artifact"]
    phase_cert = verify_phase(phase_artifact)
    if phase_cert["payload_sha256"] != packet["phase_artifact_sha256"]:
        raise ValueError("phase artifact provenance mismatch")
    placement = packet["placement"]
    d = phase_cert["degree"]
    if not _seq(placement) or len(placement) != 2*d or len(set(placement)) != 2*d or any(
        not _integer(q, 0, width-1) for q in placement
    ):
        raise ValueError("phase placement must map to distinct interface wires")
    if not _seq(packet["prefix"]) or not _seq(packet["suffix"]):
        raise ValueError("complete prefix and suffix required")
    gates = [list(g) for g in packet["prefix"]]
    for op,*q in phase_artifact["gates"]:
        gates.append([op, *(placement[i] for i in q)])
    gates.extend(list(g) for g in packet["suffix"])
    result = {"scratch_slots":packet["scratch_slots"],"gates":gates}
    source_wires, source_phase, source_resources = _region(source,width)
    target_wires, target_phase, target_resources = _region(result,width)
    if source_wires != target_wires or source_phase != target_phase:
        raise ValueError("consumer unitary mismatch: value, phase or dirty leakage")
    return {"status":"EXACT_PHASE_CONSUMER_REGION_EQUIVALENCE",
            "source_sha256":digest,"candidate_region_sha256":_digest({"interface_width":width,"source":result}),
            "packet_sha256":_digest(packet),
            "phase_artifact_sha256":phase_cert["payload_sha256"],
            "source_resources":source_resources,"candidate_resources":target_resources,
            "scope":"local region only; no global width, decoder, or score claim"}
