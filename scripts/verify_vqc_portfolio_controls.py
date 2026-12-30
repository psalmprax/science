"""Independent prepared-cache and fail-closed portfolio controls."""

import argparse
import copy
import json
from pathlib import Path

from apedp_dyn.vqc_exact_oracle import DenseExact, ProductBlocksOracle, cyclo_to_exact
from apedp_dyn.vqc_rewrite_verifier import verify_components, verify_rewrite
from scripts.verify_vqc_adaptive import primitive


def check(rows, query, oracle):
    if rows["status"] != "EXACT" or len(rows["probabilities"]) != len(query):
        raise ArithmeticError("portfolio incomplete")
    for x, v in zip(query, rows["probabilities"]):
        a = oracle.amplitude(x)
        if cyclo_to_exact(tuple(v[0]), v[1]) != a.conj() * a:
            raise ArithmeticError("probability mismatch")


def run():
    from axiom_loop.quantum.virtual_portfolio import PreparedExactPortfolio, execute

    all_cases = []
    for n in (64, 128):
        b = ProductBlocksOracle([(1, [["H", 0], ["T", 0], ["H", 0]])] * n)
        gates = primitive(b.circuit())
        query = [0, 1, (1 << n) - 1, sum(1 << q for q in range(0, n, 2))]
        p = PreparedExactPortfolio(n, gates)
        cold = p.query(query)
        check(cold, query, b)
        warm = p.query(query)
        check(warm, query, b)
        # User-owned source list and returned result edits must not poison
        # immutable admitted circuit snapshot or cached exact local results.
        gates[0] = ["X", 0]
        warm["probabilities"][0] = ((0, 0, 0, 0), 0)
        warm["certificate"]["source_id"] = "tampered"
        after = p.query(query)
        check(after, query, b)
        if after["certificate"]["source_id"] != cold["certificate"]["source_id"]:
            raise ArithmeticError("snapshot tamper")
        if (
            after["local_exact_cache_hits"] != 2
            or len(after["executions"]) != 1
            or after["identical_factor_reuses"] != n - 1
        ):
            raise ArithmeticError("cache execution contract")
        all_cases.append(
            {
                "name": f"prepared-singletons-{n}",
                "n": n,
                "query_count": len(query),
                "cold_execution_queries": sum(
                    len(x["executed_queries"]) for x in cold["executions"]
                ),
                "warm_execution_queries": sum(
                    len(x["executed_queries"]) for x in after["executions"]
                ),
                "identical_factor_reuses": after["identical_factor_reuses"],
                "cache_hits": after["local_exact_cache_hits"],
                "source_and_returned_result_mutation_preserved": True,
                "source_query_sha256": after["query_sha256"],
                "source_id": after["certificate"]["source_id"],
            }
        )
    # Relabel an entangled block across a SWAP and check full small basis.
    gates = [["H", 0], ["CX", 0, 1], ["T", 1], ["H", 1], ["SWAP", 0, 3], ["X", 2]]
    q = list(range(16))
    oracle = DenseExact(4).run(gates)
    r = PreparedExactPortfolio(4, gates)
    a = r.query(q)
    check(a, q, oracle)
    if a["rewrite"]["output_permutation"] == list(range(4)):
        raise ArithmeticError("relabel not tested")
    bad = copy.deepcopy(a["rewrite"])
    bad["output_permutation"] = list(range(4))
    try:
        verify_rewrite(bad)
    except ValueError:
        permutation_rejected = True
    else:
        raise ArithmeticError("permutation mutation accepted")
    bad = copy.deepcopy(a["factors"])
    components = [{"wires": x["wires"], "gates": x["gates"]} for x in bad]
    c = next(x for x in components if x["gates"])
    c["gates"] = []
    try:
        verify_components(4, a["rewrite"]["selected"], components)
    except ValueError:
        projection_rejected = True
    else:
        raise ArithmeticError("local projection mutation accepted")
    all_cases.append(
        {
            "name": "prepared-entangled-swap-relabel",
            "query_count": 16,
            "permutation": a["rewrite"]["output_permutation"],
            "mutated_permutation_rejected": permutation_rejected,
            "mutated_local_projection_rejected": projection_rejected,
        }
    )
    # Find a small deterministic nonlinear/interference circuit whose legal
    # query exceeds each configured nontrivial backend limit. No full-size
    # state allocation is needed; exact oracle confirms the query is valid.
    n = 6
    gates = [["H", q] for q in range(n)]
    for q in range(n - 1):
        gates += [["T", q], ["CX", q, q + 1], ["H", q], ["CCZ", q, (q + 1) % n, (q + 2) % n]]
    gates += [["T", n - 1], ["H", n - 1]]
    query = [0, 1, 7, 63]
    spec = {"n": n, "circuit": gates, "queries": {"basis_probabilities": query}}
    oracle = DenseExact(n).run(gates)
    cap = execute(spec, path_branch_budget=1, frame_support_cap=1, dense_limit=1)
    if cap["status"] != "BOUNDED_STOP" or "probabilities" in cap:
        raise ArithmeticError("all-route hard-cap did not fail closed")
    high = execute(spec, path_branch_budget=16384, frame_support_cap=4096, dense_limit=12)
    check(high, query, oracle)
    return {
        "status": "INDEPENDENT_PREPARED_CACHE_AND_FAIL_CLOSED_CONTROLS",
        "cases": all_cases,
        "hard_cap_control": {
            "low_cap_status": cap["status"],
            "low_cap_execution_ledger": [x["result"]["ledger"] for x in cap["executions"]],
            "high_cap_status": high["status"],
            "high_cap_query_count": len(query),
            "source_query_sha256": high["query_sha256"],
        },
        "quantum_advantage_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).write_text(json.dumps(run(), indent=2, sort_keys=True) + "\n")
