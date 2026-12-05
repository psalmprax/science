#!/usr/bin/env python3
"""Verify Simon's hidden-period algorithm and compare oracle-query counts."""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np

from apedp_dyn.vqc.backends import StatevectorBackend
from apedp_dyn.vqc.circuit import Circuit, Gate, Measure

RECORD = "simon_hidden_period_query_benchmark"
SCHEMA = "apedp.quantum_query.simon/1"
DEFAULT_N_VALUES = (4, 6, 8, 10)
DEFAULT_REPEATS = 8
DEFAULT_SEED = 20261205


def _row_masks_for_secret(secret: int, n: int) -> tuple[int, ...]:
    """Build n-1 independent rows whose GF(2) nullspace is span(secret)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer >= 2")
    if isinstance(secret, bool) or not isinstance(secret, int) or not 0 < secret < (1 << n):
        raise ValueError("secret must be a nonzero n-bit integer")
    pivot = (secret & -secret).bit_length() - 1
    rows = []
    for column in range(n):
        if column == pivot:
            continue
        row = 1 << column
        if (secret >> column) & 1:
            row |= 1 << pivot
        rows.append(row)
    if len(rows) != n - 1:
        raise AssertionError("oracle matrix must have exactly n-1 rows")
    return tuple(rows)


def oracle_query(x: int, row_masks: tuple[int, ...], n: int) -> int:
    """One classical black-box query to the hidden Simon function."""
    if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < (1 << n):
        raise ValueError("query x must be an n-bit integer")
    output = 0
    for bit, row in enumerate(row_masks):
        output |= ((x & row).bit_count() & 1) << bit
    return output


def build_simon_oracle_circuit(n: int, secret: int) -> Circuit:
    """Compile the query unitary U_f for the hidden linear two-to-one oracle."""
    rows = _row_masks_for_secret(secret, n)
    output_width = n - 1
    ops: list[Gate | Measure] = []
    input_qubits = tuple(range(n))
    output_qubits = tuple(range(n, n + output_width))

    ops.extend(Gate("h", (qubit,)) for qubit in input_qubits)
    for output_bit, row in enumerate(rows):
        target = output_qubits[output_bit]
        for input_bit in range(n):
            if (row >> input_bit) & 1:
                ops.append(Gate("cx", (input_bit, target)))
    ops.extend(Gate("h", (qubit,)) for qubit in input_qubits)
    ops.extend(Measure(qubit, qubit) for qubit in input_qubits)

    circuit = Circuit(
        ops=tuple(ops),
        num_qubits=2 * n - 1,
        num_bits=n,
        metadata={
            "algorithm": "simon",
            "oracle_access": "one U_f application per circuit shot",
            "oracle_promise": "unique nonzero XOR period",
        },
    )
    circuit.validate()
    return circuit


def gf2_nullspace_basis(rows: list[int] | tuple[int, ...], n: int) -> tuple[int, ...]:
    """Return a bit-mask basis for the right nullspace of a binary row matrix."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if not rows:
        return tuple(1 << index for index in range(n))
    if any(
        isinstance(row, bool) or not isinstance(row, int) or row < 0 or row >= (1 << n)
        for row in rows
    ):
        raise ValueError("each row must be an n-bit non-negative integer")

    matrix = np.asarray(
        [[(row >> column) & 1 for column in range(n)] for row in rows],
        dtype=np.uint8,
    )
    pivot_columns: list[int] = []
    pivot_row = 0
    for column in range(n):
        candidates = np.flatnonzero(matrix[pivot_row:, column])
        if candidates.size == 0:
            continue
        selected = pivot_row + int(candidates[0])
        if selected != pivot_row:
            matrix[[pivot_row, selected]] = matrix[[selected, pivot_row]]
        for row_index in range(matrix.shape[0]):
            if row_index != pivot_row and matrix[row_index, column]:
                matrix[row_index] ^= matrix[pivot_row]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == matrix.shape[0]:
            break

    free_columns = [column for column in range(n) if column not in pivot_columns]
    basis: list[int] = []
    for free_column in free_columns:
        vector = np.zeros(n, dtype=np.uint8)
        vector[free_column] = 1
        for row_index, pivot_column in enumerate(pivot_columns):
            vector[pivot_column] = matrix[row_index, free_column]
        basis.append(sum(int(vector[column]) << column for column in range(n)))
    return tuple(basis)


def _sample_to_mask(sample: tuple[bool, ...]) -> int:
    return sum(int(bit) << index for index, bit in enumerate(sample))


def quantum_simon_recover(
    oracle_circuit: Circuit,
    n: int,
    *,
    seed: int,
    max_queries: int | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Recover the one-dimensional Simon period nullspace using circuit execution."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer >= 2")
    if oracle_circuit.num_qubits != 2 * n - 1 or oracle_circuit.num_bits != n:
        raise ValueError("oracle circuit dimensions do not match n")
    oracle_circuit.validate()

    query_cap = 10 * n + 20 if max_queries is None else max_queries
    batch = 2 * n + 2 if batch_size is None else batch_size
    if isinstance(query_cap, bool) or not isinstance(query_cap, int) or query_cap < 1:
        raise ValueError("max_queries must be a positive integer")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError("batch_size must be a positive integer")

    backend = StatevectorBackend()
    observed_rows: list[int] = []
    total_queries = 0
    batch_index = 0
    recovered: int | None = None
    while total_queries < query_cap:
        shots = min(batch, query_cap - total_queries)
        result = backend.run(
            oracle_circuit,
            shots=shots,
            seed=seed + 104729 * batch_index,
            keep_states=False,
        )
        total_queries += shots
        batch_index += 1
        observed_rows.extend(_sample_to_mask(sample) for sample in result.samples)
        nullspace = gf2_nullspace_basis(observed_rows, n)
        if len(nullspace) == 1 and nullspace[0] != 0:
            recovered = nullspace[0]
            break

    final_basis = gf2_nullspace_basis(observed_rows, n)
    return {
        "recovered_secret": recovered,
        "oracle_queries": total_queries,
        "observed_samples": len(observed_rows),
        "sample_rank": n - len(final_basis),
        "nullspace_dimension": len(final_basis),
        "circuit": {
            "qubits": oracle_circuit.num_qubits,
            "bits": oracle_circuit.num_bits,
            "resources": oracle_circuit.resources(),
            "statevector_dimension": 1 << oracle_circuit.num_qubits,
        },
    }


def classical_birthday_recover(
    query: Callable[[int], int],
    n: int,
    *,
    seed: int,
    max_queries: int | None = None,
) -> dict[str, Any]:
    """Classical Simon recovery using only point queries and output collisions."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer >= 2")
    query_cap = 1 << n if max_queries is None else max_queries
    if isinstance(query_cap, bool) or not isinstance(query_cap, int) or query_cap < 1:
        raise ValueError("max_queries must be a positive integer")

    rng = np.random.default_rng(seed)
    available = np.arange(1 << n, dtype=np.int64)
    rng.shuffle(available)
    seen: dict[int, int] = {}
    queries = 0
    recovered: int | None = None
    for raw_x in available[:query_cap]:
        x = int(raw_x)
        output = int(query(x))
        queries += 1
        previous = seen.get(output)
        if previous is not None and previous != x:
            candidate = previous ^ x
            if candidate:
                recovered = candidate
                break
        else:
            seen[output] = x
    return {"recovered_secret": recovered, "oracle_queries": queries}


def run_benchmark(
    *,
    n_values: tuple[int, ...] = DEFAULT_N_VALUES,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if not n_values or any(
        isinstance(n, bool) or not isinstance(n, int) or n < 2 or n > 10 for n in n_values
    ):
        raise ValueError("n_values must be nonempty integers in [2, 10]")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for n in n_values:
        for repeat in range(repeats):
            experiment_seed = int(seed + n * 1009 + repeat * 9176)
            rng = np.random.default_rng(experiment_seed)
            secret = int(rng.integers(1, 1 << n))
            row_masks = _row_masks_for_secret(secret, n)
            circuit = build_simon_oracle_circuit(n, secret)

            quantum = quantum_simon_recover(circuit, n, seed=experiment_seed + 1)
            classical = classical_birthday_recover(
                lambda x, rows=row_masks, width=n: oracle_query(x, rows, width),
                n,
                seed=experiment_seed + 2,
            )
            rows.append({
                "n": n,
                "repeat": repeat,
                "seed": experiment_seed,
                "quantum_recovered": quantum["recovered_secret"] == secret,
                "quantum_queries": quantum["oracle_queries"],
                "quantum_candidate": quantum["recovered_secret"],
                "classical_recovered": classical["recovered_secret"] == secret,
                "classical_queries": classical["oracle_queries"],
                "classical_candidate": classical["recovered_secret"],
                "expected_secret": secret,
                "quantum_circuit": quantum["circuit"],
                "oracle_model": "one U_f call per quantum shot; one f(x) call per classical query",
            })

    summary: dict[str, Any] = {}
    for n in n_values:
        selected = [row for row in rows if row["n"] == n]
        q_queries = [row["quantum_queries"] for row in selected]
        c_queries = [row["classical_queries"] for row in selected]
        summary[str(n)] = {
            "repeats": len(selected),
            "quantum_successes": sum(bool(row["quantum_recovered"]) for row in selected),
            "classical_successes": sum(bool(row["classical_recovered"]) for row in selected),
            "mean_quantum_queries": float(np.mean(q_queries)),
            "median_quantum_queries": float(np.median(q_queries)),
            "mean_classical_queries": float(np.mean(c_queries)),
            "median_classical_queries": float(np.median(c_queries)),
            "mean_classical_to_quantum_query_ratio": float(
                np.mean(c_queries) / max(np.mean(q_queries), 1e-12)
            ),
            "theoretical_quantum_query_bound": "O(n)",
            "theoretical_classical_randomized_query_lower_bound": "Omega(2^(n/2))",
        }

    return {
        "record": RECORD,
        "schema": SCHEMA,
        "generated_on": date.today().isoformat(),
        "question": (
            "Does the canonical VQC circuit implementation correctly execute Simon's "
            "hidden-period quantum-query algorithm and recover the same secret period "
            "with fewer black-box oracle calls than classical birthday search?"
        ),
        "claim_boundary": {
            "query_model_separation_only": True,
            "P_versus_BQP_proof": False,
            "oracle_description_hidden_from_classical_algorithm": True,
            "statevector_backend_is_classical_simulation": True,
            "quantum_hardware_run": False,
        },
        "theory": {
            "quantum_queries": "O(n)",
            "classical_randomized_queries": "Omega(2^(n/2))",
            "scope": "Simon oracle query model, not an unrelativized P-versus-BQP separation",
        },
        "parameters": {
            "n_values": list(n_values),
            "repeats_per_n": repeats,
            "seed": seed,
        },
        "summary_by_n": summary,
        "runs": rows,
        "runtime_seconds": float(time.perf_counter() - started),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "limitations": [
            "The implementation uses a linear two-to-one Simon oracle with a hidden period; it does not establish a new theorem.",
            "The classical baseline receives only point queries. Giving it the explicit matrix or circuit description would invalidate the black-box lower-bound comparison.",
            "The VQC circuit is simulated on a classical statevector backend; measured simulator time is not quantum runtime.",
            "An oracle/query separation does not prove P != BQP or P = BQP.",
            "Small n provides conformance and finite-size query measurements, not asymptotic empirical proof.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("simon_query_benchmark.json"))
    parser.add_argument("--n-values", type=int, nargs="+", default=list(DEFAULT_N_VALUES))
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    record = run_benchmark(
        n_values=tuple(args.n_values),
        repeats=args.repeats,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for n, summary in record["summary_by_n"].items():
        print(
            f"n={n}: Q={summary['mean_quantum_queries']:.2f} queries, "
            f"C={summary['mean_classical_queries']:.2f} queries, "
            f"C/Q={summary['mean_classical_to_quantum_query_ratio']:.2f}, "
            f"success={summary['quantum_successes']}/{summary['repeats']} "
            f"vs {summary['classical_successes']}/{summary['repeats']}"
        )
    print(f"Record: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
