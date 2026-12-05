"""Conformance tests for the random Simon query-model benchmark."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.vqc.backends import StatevectorBackend
from scripts.benchmark_simon_query_separation import (
    _quotient_index,
    build_simon_oracle_circuit,
    build_simon_oracle_unitary,
    classical_birthday_recover,
    gf2_nullspace_basis,
    make_random_simon_instance,
    quantum_simon_recover,
)


def test_random_oracle_has_exactly_the_promised_period_and_distinct_coset_labels():
    n = 6
    secret, output_table, query = make_random_simon_instance(n, seed=71)
    assert len(set(output_table)) == 1 << (n - 1)
    for x in range(1 << n):
        assert query(x) == query(x ^ secret)
    periods = [
        candidate
        for candidate in range(1, 1 << n)
        if all(query(x) == query(x ^ candidate) for x in range(1 << n))
    ]
    assert periods == [secret]
    assert len({_quotient_index(x, secret, n) for x in range(1 << n)}) == 1 << (n - 1)


def test_gf2_nullspace_recovers_a_single_secret_vector():
    n = 5
    secret = 0b10110
    pivot = (secret & -secret).bit_length() - 1
    rows = tuple(
        (1 << column) | ((1 << pivot) if ((secret >> column) & 1) else 0)
        for column in range(n)
        if column != pivot
    )
    assert gf2_nullspace_basis(rows, n) == (secret,)




def test_reversible_qrom_unitary_matches_random_simon_function_on_every_basis_pair():
    from apedp_dyn.vqc.circuit import Circuit, Gate

    n = 4
    secret, output_table, query = make_random_simon_instance(n, seed=613)
    oracle = build_simon_oracle_unitary(n, secret, output_table)
    output_width = n - 1
    backend = StatevectorBackend()

    for x in range(1 << n):
        for y in range(1 << output_width):
            prep_ops = tuple(
                [Gate("x", (bit,)) for bit in range(n) if (x >> bit) & 1]
                + [
                    Gate("x", (n + bit,))
                    for bit in range(output_width)
                    if (y >> bit) & 1
                ]
            )
            prepared = Circuit(
                ops=prep_ops + oracle.ops,
                num_qubits=oracle.num_qubits,
                num_bits=0,
                ancillas=oracle.ancillas,
            )
            result = backend.run(prepared, shots=1, seed=x * 17 + y, keep_states=True)
            assert result.final_states is not None
            state = result.final_states[0]
            expected_output = y ^ query(x)
            expected_basis_index = x | (expected_output << n)
            assert abs(state[expected_basis_index]) ** 2 == pytest.approx(1.0, abs=1e-10)
            assert np.sum(np.abs(state) ** 2) == pytest.approx(1.0, abs=1e-10)


def test_quantum_simon_circuit_recovers_period_for_random_oracle():
    n = 5
    secret, table, _query = make_random_simon_instance(n, seed=91)
    circuit = build_simon_oracle_circuit(n, secret, table)
    result = quantum_simon_recover(circuit, n, seed=7, max_queries=120, batch_size=20)
    assert result["recovered_secret"] == secret
    assert result["oracle_queries"] <= 120
    assert result["sample_rank"] == n - 1
    assert result["circuit"]["qubits"] == 3 * n - 4
    assert all((row & secret).bit_count() % 2 == 0 for row in result["observed_constraint_rows"])


def test_qrom_work_ancillas_return_to_zero_on_every_shot():
    n = 4
    secret, table, _query = make_random_simon_instance(n, seed=27)
    circuit = build_simon_oracle_circuit(n, secret, table)
    result = StatevectorBackend().run(circuit, shots=8, seed=19, keep_states=True)
    assert result.final_states is not None
    basis = np.arange(1 << circuit.num_qubits)
    excited = np.zeros_like(basis, dtype=bool)
    for ancilla in circuit.ancillas:
        excited |= ((basis >> ancilla) & 1).astype(bool)
    for state in result.final_states:
        leakage = float(np.sum(np.abs(state[excited]) ** 2))
        assert leakage < 1e-10


def test_classical_birthday_query_recovers_secret_and_stops_at_collision():
    n = 6
    secret, _table, query = make_random_simon_instance(n, seed=31)
    result = classical_birthday_recover(query, n, seed=3)
    assert result["recovered_secret"] == secret
    assert 2 <= result["oracle_queries"] <= (1 << n)


def test_benchmark_runs_and_marks_scope_as_query_model_only():
    from scripts.benchmark_simon_query_separation import run_benchmark

    record = run_benchmark(n_values=(3, 4), repeats=2, seed=11)
    assert record["claim_boundary"]["query_model_separation_only"] is True
    assert record["claim_boundary"]["P_versus_BQP_proof"] is False
    assert record["all_recovery_checks_passed"]
    assert len(record["runs"]) == 4
    assert all(row["quantum_recovered"] and row["classical_recovered"] for row in record["runs"])
