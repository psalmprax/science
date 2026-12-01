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

#: Plans frozen before 1 December 2026 (their digests existed then). PREREG-NO-SWITCH-2026-11 is not among them:
#: frozen on 30 November after an outside cold review, it has its review file.
FROZEN_BEFORE_THE_RULE = frozenset({
    "BLIND-L2", "CONTRAST", "COUNTERFEIT", "CRYPTO-CAL", "FT-PREP", "GRAPHS", "LAW-AUDIT-FINANCE",
    "LAW-AUDIT-FINANCE-MORE", "LLM-CONTROLLER", "LLM-PROPOSER", "MAIN-SEARCH", "MARKET-PLANTED", "MEMORY", "MMLM-CM",
    "MMLM-L", "MMLM-ORDER", "MMLM-QI", "MMLM-S", "MMLM-S2", "ODE-ADDITIONS", "ODE-BLIND", "ODE-MAIN-SEARCH",
    "ODE-REFINED", "PDE-2D", "PHYSICS-J1", "PORTFOLIO-SEARCH", "REAL-TABLES", "REFEREE-STRUCTURE", "REFINED-SEARCH",
    "SRBENCH-BASELINE", "SRBENCH-EXTERNAL", "VIDEO-FLOW", "VIDEO-HYBRID", "VOUCHED-SRBENCH", "VOUCHING-V2",
})
#: Results recorded before 1 December 2026. The finance audits are not here: their results are recorded after the
#: rule, so each needs its review's section "Before the result".
RECORDED_BEFORE_THE_RULE = frozenset({
    "BLIND-L2", "CONTRAST", "COUNTERFEIT", "CRYPTO-CAL", "CRYPTO-PIT", "FT-PREP", "GRAPHS", "LLM-CONTROLLER",
    "LLM-PROPOSER", "MAIN-SEARCH", "MARKET-PLANTED", "MEMORY", "MMLM-CM", "MMLM-L", "MMLM-ORDER", "MMLM-QI", "MMLM-S",
    "MMLM-S2", "ODE-ADDITIONS", "ODE-BLIND", "ODE-MAIN-SEARCH", "ODE-REFINED", "PDE-2D", "PORTFOLIO-SEARCH",
    "REAL-TABLES", "REFEREE-STRUCTURE", "REFINED-SEARCH", "SRBENCH-BASELINE", "SRBENCH-EXTERNAL", "VIDEO-FLOW",
    "VIDEO-HYBRID", "VOUCHED-SRBENCH", "VOUCHING-V2",
})
FIELDS = ("**Reviewer:**", "**Not an author of the plan:** yes", "**Checks done:**", "**Findings and what was done:**")
SUFFIX = "-2026-11"


def _name(plan_id: str) -> str:
    """``PREREG-NO-SWITCH-2026-11`` -> ``NO-SWITCH``."""
    return re.sub(r"-\d{4}-\d{2}$", "", plan_id.removeprefix("PREREG-"))


def _section(text: str, heading: str) -> str | None:
    match = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^## |\Z)", text, flags=re.MULTILINE | re.DOTALL)
    return match.group(1) if match else None


def _review_problems(plan: str, heading: str) -> list[str]:
    path = PREREG / f"REVIEW-{plan}{SUFFIX}.md"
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
    return sorted(re.sub(r"-\d{4}-\d{2}$", "", p.stem.removeprefix("RESULT-")) for p in PREREG.glob("RESULT-*.md"))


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
    assert "NO-SWITCH" not in FROZEN_BEFORE_THE_RULE
    assert not {"LAW-AUDIT-FINANCE", "LAW-AUDIT-FINANCE-MORE", "NO-SWITCH"} & RECORDED_BEFORE_THE_RULE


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
    (tmp_path / f"REVIEW-X{SUFFIX}.md").write_text(text, encoding="utf-8")
    assert (not _review_problems("X", heading)) is ok
