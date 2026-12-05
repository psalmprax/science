"""Conformance tests for the Simon query-model benchmark."""
from __future__ import annotations

from scripts.benchmark_simon_query_separation import (
    _row_masks_for_secret,
    build_simon_oracle_circuit,
    classical_birthday_recover,
    gf2_nullspace_basis,
    oracle_query,
    quantum_simon_recover,
)


def test_linear_simon_oracle_has_exactly_the_promised_period():
    n = 6
    secret = 0b101101
    rows = _row_masks_for_secret(secret, n)
    for x in range(1 << n):
        assert oracle_query(x, rows, n) == oracle_query(x ^ secret, rows, n)
    periods = [
        candidate
        for candidate in range(1, 1 << n)
        if all(
            oracle_query(x, rows, n) == oracle_query(x ^ candidate, rows, n)
            for x in range(1 << n)
        )
    ]
    assert periods == [secret]


def test_gf2_nullspace_recovers_a_single_secret_vector():
    n = 5
    secret = 0b10110
    rows = _row_masks_for_secret(secret, n)
    assert gf2_nullspace_basis(rows, n) == (secret,)


def test_quantum_simon_circuit_recovers_hidden_period():
    n = 5
    secret = 0b10101
    circuit = build_simon_oracle_circuit(n, secret)
    result = quantum_simon_recover(circuit, n, seed=7, max_queries=100, batch_size=20)
    assert result["recovered_secret"] == secret
    assert result["oracle_queries"] <= 100
    assert result["sample_rank"] == n - 1
    assert result["circuit"]["qubits"] == 2 * n - 1


def test_classical_birthday_query_recovers_secret_and_stops_at_collision():
    n = 6
    secret = 0b100101
    rows = _row_masks_for_secret(secret, n)
    result = classical_birthday_recover(
        lambda x: oracle_query(x, rows, n),
        n,
        seed=3,
    )
    assert result["recovered_secret"] == secret
    assert 2 <= result["oracle_queries"] <= (1 << n)


def test_benchmark_runs_and_marks_scope_as_query_model_only():
    from scripts.benchmark_simon_query_separation import run_benchmark

    record = run_benchmark(n_values=(3, 4), repeats=2, seed=11)
    assert record["claim_boundary"]["query_model_separation_only"] is True
    assert record["claim_boundary"]["P_versus_BQP_proof"] is False
    assert len(record["runs"]) == 4
    assert all(row["quantum_recovered"] and row["classical_recovered"] for row in record["runs"])
