"""AGENTS.md 1.6 made structural: a cold review on record before a plan is frozen and before its result is recorded.

An outside review of 1 December 2026 found the rule the weakest link of the repository's governance: asserted, and in
most rounds done by the agent that wrote the plan. Since that date the owner's word makes it mechanical:

* every plan frozen by a ``preregistration/DIGEST-*.json`` has ``preregistration/REVIEW-<plan>.md`` with a section
  **Before freezing**;
* every recorded result ``preregistration/RESULT-<plan>.md`` has a section **Before the result** in the same file;
* each section names the reviewer, says the reviewer is not an author of the plan, and lists the checks done and the
  findings with what was done about each.

The plans and results recorded before the rule are named below and are not held to it; the record of what review
each had is in its own files. A name cannot be added to those lists after 1 December 2026: the lists are pinned by
their length and contents here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "preregistration"

#: Plans frozen before 1 December 2026 (their digests existed then), keyed on full dated plan IDs so that
#: a later plan reusing a pre-rule stem (for example ``-2026-12``) cannot inherit an exemption.
#: PREREG-NO-SWITCH-2026-11 is not among them: frozen on 30 November after an outside cold review, it has its review file.
FROZEN_BEFORE_THE_RULE = frozenset({
    "BLIND-L2-2026-11", "CONTRAST-2026-11", "COUNTERFEIT-2026-11", "CRYPTO-CAL-2026-11", "FT-PREP-2026-11",
    "GRAPHS-2026-11", "LAW-AUDIT-FINANCE-2026-11", "LAW-AUDIT-FINANCE-MORE-2026-11", "LLM-CONTROLLER-2026-11",
    "LLM-PROPOSER-2026-11", "MAIN-SEARCH-2026-11", "MARKET-PLANTED-2026-11", "MEMORY-2026-11", "MMLM-CM-2026-11",
    "MMLM-L-2026-11", "MMLM-ORDER-2026-11", "MMLM-QI-2026-11", "MMLM-S-2026-11", "MMLM-S2-2026-11",
    "ODE-ADDITIONS-2026-11", "ODE-BLIND-2026-11", "ODE-MAIN-SEARCH-2026-11", "ODE-REFINED-2026-11", "PDE-2D-2026-11",
    "PHYSICS-J1-2026-11", "PORTFOLIO-SEARCH-2026-11", "REAL-TABLES-2026-11", "REFEREE-STRUCTURE-2026-11",
    "REFINED-SEARCH-2026-11", "SRBENCH-BASELINE-2026-11", "SRBENCH-EXTERNAL-2026-11", "VIDEO-FLOW-2026-11",
    "VIDEO-HYBRID-2026-11", "VOUCHED-SRBENCH-2026-11", "VOUCHING-V2-2026-11",
})
#: Results recorded before 1 December 2026, keyed on full dated plan IDs. The finance audits are not here:
#: their results are recorded after the rule, so each needs its review's section "Before the result".
RECORDED_BEFORE_THE_RULE = frozenset({
    "BLIND-L2-2026-11", "CONTRAST-2026-11", "COUNTERFEIT-2026-11", "CRYPTO-CAL-2026-11", "CRYPTO-PIT-2026-11",
    "FT-PREP-2026-11", "GRAPHS-2026-11", "LLM-CONTROLLER-2026-11", "LLM-PROPOSER-2026-11", "MAIN-SEARCH-2026-11",
    "MARKET-PLANTED-2026-11", "MEMORY-2026-11", "MMLM-CM-2026-11", "MMLM-L-2026-11", "MMLM-ORDER-2026-11",
    "MMLM-QI-2026-11", "MMLM-S-2026-11", "MMLM-S2-2026-11", "ODE-ADDITIONS-2026-11", "ODE-BLIND-2026-11",
    "ODE-MAIN-SEARCH-2026-11", "ODE-REFINED-2026-11", "PDE-2D-2026-11", "PORTFOLIO-SEARCH-2026-11",
    "REAL-TABLES-2026-11", "REFEREE-STRUCTURE-2026-11", "REFINED-SEARCH-2026-11", "SRBENCH-BASELINE-2026-11",
    "SRBENCH-EXTERNAL-2026-11", "VIDEO-FLOW-2026-11", "VIDEO-HYBRID-2026-11", "VOUCHED-SRBENCH-2026-11",
    "VOUCHING-V2-2026-11",
})
FIELDS = ("**Reviewer:**", "**Not an author of the plan:** yes", "**Checks done:**", "**Findings and what was done:**")


def _name(plan_id: str) -> str:
    """``PREREG-NO-SWITCH-2026-11`` -> ``NO-SWITCH-2026-11`` (preserves the date suffix)."""
    return plan_id.removeprefix("PREREG-")


def _section(text: str, heading: str) -> str | None:
    match = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^## |\Z)", text, flags=re.MULTILINE | re.DOTALL)
    return match.group(1) if match else None


def _review_problems(plan: str, heading: str) -> list[str]:
    path = PREREG / f"REVIEW-{plan}.md"
    if not path.is_file():
        return [f"{path.name} is missing"]
    section = _section(path.read_text(encoding="utf-8"), heading)
    if section is None:
        return [f"{path.name} has no section '{heading}'"]
    missing = [field for field in FIELDS if field not in section]
    findings = section.split("**Findings and what was done:**")[-1].strip() if "**Findings and what was done:**" in section else ""
    return [f"{path.name} '{heading}' lacks {missing}"] if missing else ([] if findings else [f"{path.name} '{heading}' lists no findings"])


def _frozen_plans() -> list[str]:
    return sorted(_name(json.loads(p.read_text(encoding="utf-8"))["preregistration"]) for p in PREREG.glob("DIGEST-*.json"))


def _recorded_results() -> list[str]:
    return sorted(p.stem.removeprefix("RESULT-") for p in PREREG.glob("RESULT-*.md"))


def test_every_plan_frozen_since_the_rule_has_its_cold_review_on_record() -> None:
    problems = [p for plan in _frozen_plans() if plan not in FROZEN_BEFORE_THE_RULE
                for p in _review_problems(plan, "Before freezing")]
    assert not problems, problems


def test_every_result_recorded_since_the_rule_has_its_cold_review_on_record() -> None:
    problems = [p for plan in _recorded_results() if plan not in RECORDED_BEFORE_THE_RULE
                for p in _review_problems(plan, "Before the result")]
    assert not problems, problems


def test_the_lists_of_what_came_before_the_rule_do_not_grow() -> None:
    # Adding a name here would exempt a new plan or result from its review.
    assert len(FROZEN_BEFORE_THE_RULE) == 35 and len(RECORDED_BEFORE_THE_RULE) == 33
    assert all(re.fullmatch(r"[A-Z0-9-]+-2026-11", name) for name in FROZEN_BEFORE_THE_RULE)
    assert all(re.fullmatch(r"[A-Z0-9-]+-2026-11", name) for name in RECORDED_BEFORE_THE_RULE)
    assert "NO-SWITCH-2026-11" not in FROZEN_BEFORE_THE_RULE
    assert not {"LAW-AUDIT-FINANCE-2026-11", "LAW-AUDIT-FINANCE-MORE-2026-11", "NO-SWITCH-2026-11"} & RECORDED_BEFORE_THE_RULE


@pytest.mark.parametrize("text, heading, ok", [
    ("## Before freezing\n- **Reviewer:** R\n- **Not an author of the plan:** yes\n- **Checks done:** c\n"
     "- **Findings and what was done:** f\n", "Before freezing", True),
    ("## Before freezing\n- **Reviewer:** R\n- **Checks done:** c\n- **Findings and what was done:** f\n",
     "Before freezing", False),
    ("## Before freezing\n- **Reviewer:** R\n- **Not an author of the plan:** yes\n- **Checks done:** c\n"
     "- **Findings and what was done:**\n## Before the result\n", "Before freezing", False),
    ("## Before freezing\n- **Reviewer:** R\n", "Before the result", False),
])
def test_a_review_without_its_fields_or_its_section_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               text: str, heading: str, ok: bool) -> None:
    monkeypatch.setitem(globals(), "PREREG", tmp_path)
    (tmp_path / "REVIEW-X-2026-12.md").write_text(text, encoding="utf-8")
    assert (not _review_problems("X-2026-12", heading)) is ok


def test_a_later_plan_reusing_a_pre_rule_stem_cannot_bypass_cold_review(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(globals(), "PREREG", tmp_path)
    valid = (
        "## Before freezing\n- **Reviewer:** R\n- **Not an author of the plan:** yes\n- **Checks done:** c\n"
        "- **Findings and what was done:** f\n\n"
        "## Before the result\n- **Reviewer:** R\n- **Not an author of the plan:** yes\n- **Checks done:** c\n"
        "- **Findings and what was done:** f\n"
    )
    # Even if the pre-rule 2026-11 review files exist, a 2026-12 plan or result reusing the stem must have its own.
    (tmp_path / "REVIEW-LAW-AUDIT-FINANCE-2026-11.md").write_text(valid, encoding="utf-8")
    (tmp_path / "REVIEW-MAIN-SEARCH-2026-11.md").write_text(valid, encoding="utf-8")
    (tmp_path / "DIGEST-LAW-AUDIT-FINANCE-2026-12.json").write_text(
        json.dumps({"preregistration": "PREREG-LAW-AUDIT-FINANCE-2026-12", "sha256": {}}), encoding="utf-8"
    )
    (tmp_path / "RESULT-MAIN-SEARCH-2026-12.md").write_text("# Result\n", encoding="utf-8")

    with pytest.raises(AssertionError, match=r"REVIEW-LAW-AUDIT-FINANCE-2026-12\.md is missing"):
        test_every_plan_frozen_since_the_rule_has_its_cold_review_on_record()
    with pytest.raises(AssertionError, match=r"REVIEW-MAIN-SEARCH-2026-12\.md is missing"):
        test_every_result_recorded_since_the_rule_has_its_cold_review_on_record()


def test_a_plan_and_result_dated_2026_12_pass_with_their_matching_review_file(tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(globals(), "PREREG", tmp_path)
    review = (
        "## Before freezing\n- **Reviewer:** R\n- **Not an author of the plan:** yes\n- **Checks done:** c\n"
        "- **Findings and what was done:** f\n\n"
        "## Before the result\n- **Reviewer:** R\n- **Not an author of the plan:** yes\n- **Checks done:** c\n"
        "- **Findings and what was done:** f\n"
    )
    (tmp_path / "DIGEST-LAW-AUDIT-FINANCE-CORRECTED.json").write_text(
        json.dumps({"preregistration": "PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12", "sha256": {}}), encoding="utf-8"
    )
    (tmp_path / "RESULT-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md").write_text("# Result\n", encoding="utf-8")
    (tmp_path / "REVIEW-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md").write_text(review, encoding="utf-8")

    test_every_plan_frozen_since_the_rule_has_its_cold_review_on_record()
    test_every_result_recorded_since_the_rule_has_its_cold_review_on_record()
