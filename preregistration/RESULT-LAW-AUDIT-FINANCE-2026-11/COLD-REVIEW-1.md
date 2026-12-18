# Cold review 1 (verbatim): a fresh, zero-context Claude agent session

Kept exactly as written, outside the repository, before the second review was seen. SHA-256 of the two files as
written: `REVIEW.md` `260ed4568eabdfc6…` (part 1, ten checks) and `PART2.md` `5db3799e3e82388b…` (part 2,
adversarial critique). The owner was given those hashes before pasting the second review. Below, part 1, then part 2.

---

# Cold review: PREREG-LAW-AUDIT-FINANCE-2026-11 and PREREG-LAW-AUDIT-FINANCE-MORE-2026-11 (run of 1 December 2026)

## Before the result

- Reviewer: automated cold review by a fresh, zero-context general-purpose agent session of Claude (same model family as the plans' author, which was Claude Opus 5.5); launched by the author's session on the owner's instruction; it did not see the author's conversation or working copy
- Not an author of the plan: yes (this session); same model family as the author: yes. This is mechanical verification, not independent human review
- Commit reviewed: 4a46dd31aa430addac3b3381e11d6910fae5a377; run commit: 2fb2a9722ace603afb42f2111b46a27db4465305; date: 2026-12-01 (UTC)

How the review was done:

- Fresh shallow clones from GitHub: `/tmp/coldreview` at 4a46dd31 and `/tmp/coldreview_run` at 2fb2a97 (`git init; git fetch --depth 1 origin <sha>; git checkout FETCH_HEAD`). The author's working copy was not opened.
- GitHub records were read with `env -u GH_TOKEN gh api ...`, and the branch list with `git ls-remote`. The `run` job log (job 142310781648) and `smoke` job log (job 142309163393) were saved to `/tmp/coldreview_log/`.
- The development panel and the manifest were downloaded by their exact paths at the pinned data commit (the URL the job used) into `/tmp/coldreview_data/`. The `market-data` branch was not cloned. No file named `panel_holdout*` was fetched, opened, hashed or decompressed. In the manifest, the keys about the holdout were skipped and their values were not printed.
- Every computation used Python 3 with only the standard library, run with `python3 -I` (scripts in `/tmp/coldreview_scripts/`). The audit code was not rerun because it needs numpy, scipy and pandas.

## Checks done

### 1. Frozen files: match

`check1.py /tmp/coldreview_run /tmp/coldreview` takes the SHA-256 of every path listed in each digest, at the run commit and at the reviewed commit, and compares it with the digest and with `results.json` → `frozen`.

- `DIGEST-LAW-AUDIT-FINANCE.json`: all 6 entries equal the files at 2fb2a97. The files are unchanged at 4a46dd31, and the 6 entries equal batch 1's `frozen`.
- `DIGEST-LAW-AUDIT-FINANCE-MORE.json`: all 9 entries equal the files at 2fb2a97. The files are unchanged at 4a46dd31, and the 9 entries equal batch 2's `frozen`. Neither `frozen` block has a key that is not in its digest.
- The 12 distinct files and their hashes:
  - `law_audit.py` 082e3f29…
  - `law_audit_worlds.py` bebeb157…
  - `law_audit_more.py` 46318bde…
  - `law_audit_more_worlds.py` 1b8bb8fb…
  - `run_law_audit_finance.py` b80450bc…
  - `run_law_audit_finance_more.py` d97c053a…
  - PREREG batch 1 2f485e32…
  - PREREG batch 2 5ddad30f…
  - POWER batch 1 `calibration.json` 85b322ed…, `summary.json` f76331a5…
  - POWER batch 2 `calibration.json` 47416ff0…, `summary.json` dd3d8ef6…
- The digest files are byte-identical at both commits.
- `gh api repos/.../commits?path=<file>&sha=2fb2a97` shows a single commit for each digest, plan, module and runner, and for `.github/workflows/law-audit-finance.yml`:
  - 4b4bac67 (2026-11-20T20:19Z) for batch 1;
  - c4f4a92e (2026-11-21T01:53Z) for batch 2 and the workflow.
  
  Nothing changed between freezing and the run.
- The job's `check_frozen()` exits on any difference, and the job succeeded.

### 2. Data: match

- Run log line 606: `96b5ee0b88c4dd5c004565f2582c8683b440513ad5dc9f8d511a0fb49fa4644e  .../panel_development.csv.gz`. This equals the SHA-256 in both plans (batch 1 line 47, batch 2 line 61).
- I downloaded the same file myself (`curl https://raw.githubusercontent.com/psalmprax/science/a598b83c…/crypto_usdt_daily/panel_development.csv.gz`; `sha256sum`) and got the same hash, 96b5ee0b…4fa4644e. The data branch's `manifest.json` pins the same hash for that file.
- `git ls-remote`: `market-data` is still at a598b83c. Its build workflow last ran on 2026-11-17.
- The job did not read the holdout:
  - `grep -ci holdout` on the run log gives 0, and the same on the smoke log gives 0.
  - The only data download in the log is the curl of `panel_development.csv.gz` (lines 593–594).
  - The checkout fetched only 2fb2a97 at depth 1 (line 104). `git ls-tree -r` at 2fb2a97 has no `crypto_usdt_daily/` path, so no holdout file was on the runner.
  - Both runners read only `panel_dir / "panel_development.csv.gz"`.
  - No other workflow at 2fb2a97 references the panel, except `market-data.yml`, which runs only on `market-data-build`.

### 3. Raw outputs: match

- `git cat-file blob HEAD:<path> | sha256sum` at 4a46dd31:
  - batch 1 `results.json` 6368e00bd30e6fcd96a48f1e7308a8db3e322e34b7151ef45d7e172f32502abb;
  - batch 2 `results.json` 138bc78dbd3398a0a0ea3eb3927a8ab824ee73d9354e16c63cc341566f460427.
- These equal the checksums the job printed (log lines 677 and 804) and the prefixes in the draft.
- `rebuild.py` decoded the base64 gzip tars between `=====BEGIN-TAR=====`/`=====END-TAR=====` and `=====BEGIN-TAR-MORE=====`/`=====END-TAR-MORE=====` in memory. Each holds one `./results.json` (19,897 and 27,818 bytes). Both are byte-identical to the files at 4a46dd31.
- The uploaded artifacts still exist (`law-audit-finance-results`, `law-audit-finance-more-results`, not expired). Downloading them was refused by the network proxy (see U5).

### 4. Denominators, resampling, widening: match

- `results.json` (both batches): `audit.assets` 488, `audit.asset_days` 593331, `panel.assets_in_file` 692, `panel.days` 1826, period 2021-01-01..2025-12-31.
- `denominators.py` recomputes these from the panel with the frozen rules of `prepare()`: returns between consecutive positive closes inside the period, the first 5 of each asset dropped, at least 250 left. It reads 692 `_CLOSE` columns and 1,826 consecutive dates, and finds 488 assets entering with 593,331 asset-days. Exact match.
- The plan's "559 assets with a bar, 606,434 asset-days (from the panel's manifest)":
  - from the manifest (first..last bar clipped to the period), `manifest_counts.py` gives exactly 559 and 606,434;
  - from the file, `bars.py` finds 559 assets with at least one bar; 133 of the 692 columns are empty in the period.
- Settings in both `results.json` files:
  - block_days 90, resamples 4000, seed 20261120, level 0.01, skip_first 5, min_days 250. These are as fixed in both plans.
  - 20 blocks: 1,826 days make 21 blocks of 90, and the last block of 26 days joins the one before, as in `block_index`.
- Widening factors in `results.json` equal the plans' tables and the frozen `calibration.json` `stretch` of each batch:
  - batch 1: tail 2.3, random 1.5, memory 1.3, leverage 1.3, volume 1.1, independent 1.3;
  - batch 2: asymmetry 1.2, gaussianity 1.5, conditional 1.8, still_heavy 1.6, cascade 1.3, momentum 1.5, flow 1.3.

### 5. Every number in the two tables: 11 of 14 rows match; 3 values (4 cells) MISMATCH by 0.001

`tables.py` parses the 14 table rows of `DRAFT.md`. For each row it compares the estimate, low, high and published set with `audit.readings`, using rounding to the draft's decimals.

Matches:

- All 14 published sets equal `readings[*].published` and the plans' wording:
  - {0}; above 0; (2, 5); [2.72, 3.13] (the JSON holds 2.7199999999999998 = 2.84 − 0.12); {1}; [0.2, 0.4]; below 0;
  - above 0 for all of batch 2.
- All 14 estimates.
- 24 of the 28 interval bounds.

MISMATCH (see F1):

- `tail` and `tail_cubic` low: the draft has 2.172; the raw value 2.1714874… rounds to 2.171.
- `random` high: the draft has 1.036; the raw value 1.0354586… rounds to 1.035.
- `flow` high: the draft has +0.003; the raw value 0.0024976… rounds to +0.002.

Other values:

- `forms`: tail +0.07156 [+0.03850, +0.10502] gives `published_form`; memory +0.03679 [−0.00215, +0.05501] gives `not_decided`. This matches the draft's sentence on the form tests.
- `audit.numbers.flow_same_day` estimate 0.3407343, which rounds to 0.341. This matches the draft's 0.341 and 0.34. Its percentile interval is [0.310, 0.370].

### 6. Controls first: match (the order of reading could not be verified, U3)

- Batch 1: `independent` = `fails` and `volume` = `survives`. This meets plan 1, expectation 1.
- Batch 2: `still_heavy` = `survives`, and `flow_same_day` = 0.341, above the plan's 0.1. Its whole percentile interval is also above 0.1. This meets plan 2, expectation 1, so `flow` also gets a verdict.
- The runners compute and print all verdicts in one pass (log lines 622–628 and 751–757); no step in the code gates on the controls. Both controls held, so the order of reading changes no outcome.

### 7. Each verdict by the frozen rule: match (14 of 14)

- I transcribed `law_audit.verdict()` and `law_audit.stretched()` into `tables.py`.
- Recomputing each widened interval from `numbers.<n>.estimate`, `percentile` and `stretch` reproduces `readings.low/high` within 1e-12 for all 14 rows.
- The verdict recomputed from low/high/published equals `readings.verdict`, the log and the draft for all 14 rows:
  - batch 1: independent fails, volume survives, tail survives, tail_cubic not rejected, random not rejected, memory not rejected, leverage not rejected;
  - batch 2: still_heavy survives, cascade survives, momentum fails (the whole interval [−0.0791, −0.0196] is below 0), asymmetry not rejected, gaussianity not rejected, conditional not rejected, flow not rejected.

### 8. Expectation scoring against the plans' wording: match (14 of 14)

Batch 1 (plan lines 196–209):

1. Controls: held.
2. Tail between 2.0 and 2.6: 2.681 is outside, so missed. It is below the inverse cubic range (2.681 < 2.72), as the draft says.
3. `random` below 1: 0.9305, held. The interval [0.802, 1.035] contains 1, as the draft says.
4. `memory` not rejected with an estimate in [0.1, 0.6]: 0.14, not rejected, held.
5. `leverage` "**positive**": the estimate is +0.00477, and the interval [−0.028, +0.035] contains 0. The plan states only the sign, and the estimate's sign is positive. The draft's "held in sign only", with the note that the interval contains zero, is an accurate and conservative reading.
6. `volume` above 0.2: 0.346, held.
7. Form tests: tail `published_form`, memory `not_decided`, held.

Batch 2 (plan lines 218–233):

1. `still_heavy` survives and taker check 0.341 > 0.1: held.
2. `gaussianity` survives: not rejected, so missed.
3. `conditional` survives: not rejected, so missed.
4. `asymmetry` not rejected and within 0.05 of 0: −0.0117, held.
5. `cascade` not rejected: it survives, so missed.
6. `momentum` does not survive: it fails, held. The draft's "sign is reversed" is right: all four look-backs are negative, −0.047, −0.050, −0.054 and −0.047.
7. `flow` fails: not rejected, so missed. The estimate −0.0148 is negative, and the interval [−0.0357, +0.0025] includes 0.

The four "missed" in batch 2 are expectations 2, 3, 5 and 7. All are correct.

### 9. Consequences: mostly match; one MISMATCH (F2)

Matches the plans:

- Batch 1's `independent` is "Control, known to be false" (row C), not a law, so no filing.
- `momentum` fails, so it is filed within seven days as a dated claim on bars from 2026-11-01 on, with bound and due date fixed at filing (plan 2, lines 240–243).
- Survivors are filed and become controls (plan 1, lines 222–223; plan 2, lines 244–245):
  - `tail` (law 1) and `volume` (law 5) in batch 1;
  - `cascade` and `still_heavy` (claim 8′) in batch 2.
- `tail_cubic` (1′, "a law of its own") and all other not-rejected numbers: recorded with their interval, no claim filed.
- Nothing goes to the promotion referee, and no route default changes (plan 1, lines 227–228; plan 2, lines 248–250).
- The deadline "by 8 December 2026 at the latest" is 7 days after the run of 1 December. The plans say only "within seven days" with no anchor, so this is the stricter reading (see O4).

MISMATCH: for `momentum`, the draft adds "It becomes the starting point of a search for what holds instead, under its own preregistration" and presents it as the plans' rule. Only plan 1 (lines 220–221) has that clause, and plan 2 governs `momentum`. Plan 2's fail rule (lines 240–243) has no such clause.

### 10. Nothing else ran: match within GitHub's records (U4 for anything outside them)

- `git ls-remote --heads ... 'law-audit-finance*'` and `gh api branches` (157 branches, filtered) give exactly 3 branches:
  - `law-audit-finance-run-1` at 2fb2a972;
  - `law-audit-finance-smoke-1` at 4b4bac67;
  - `law-audit-finance-smoke-2` at c4f4a92e.
- All runs of workflow 425400346 (`law-audit-finance.yml`):
  - 44810346728 (smoke-1, 2026-11-20);
  - 44852832692 (smoke-2, 2026-11-21);
  - 46549588581 (run-1, 2026-12-01T00:58:39Z, push, success, `run_attempt` 1).
  
  There is no other run and no re-run. Runs from deleted branches would still be listed.
- Other workflows triggered by the same push were checked:
  - "APEDP CI/CD" 46549588610 was cancelled;
  - CodeQL 46549588569 was cancelled;
  - "Workflow files are valid" 46549588573 (actionlint) succeeded.
  
  None of them references the panel.
- Within the run, the first batch printed its results at 01:03:17–18. The second batch's step started at 01:03:18.02, after the first had printed, as both plans require.
- `gh api compare/2fb2a97...4a46dd31` lists 38 changed files and none is a frozen file or the finance workflow.
- `compare/4a46dd31...stage`: `stage` is 1 commit ahead and touches no finance-audit file, so the draft and raw outputs are on `stage` as stated.
- The draft's run facts match the run record:
  - run 46549588581;
  - branch `law-audit-finance-run-1` at 2fb2a97;
  - `run_started_at` 2026-12-01T00:58:39Z;
  - both batches in the single `run` job.

## Findings and what was done about each

**F1, MISMATCH: three interval bounds in the draft tables (four cells) are off by one in the third decimal.**

| Draft cell | Draft value | Raw value | Correct 3-decimal value |
|---|---|---|---|
| `tail` and `tail_cubic` low | 2.172 | 2.17149 | 2.171 |
| `random` high | 1.036 | 1.03546 | 1.035 |
| `flow` high | +0.003 | +0.00250 | +0.002 |

- The cause is double rounding: the job log prints 4 decimals (2.1715, 1.0355, 0.0025), and rounding those half-up to 3 decimals gives the draft's values.
- No verdict, expectation score or consequence depends on these digits.
- The draft's check 5 claims every number matches `results.json`, so this is a mismatch.
- What was done: reported to the owner; nothing changed by the reviewer.

**F2, MISMATCH: a consequence attributed to the plans that the governing plan does not contain.**

- Under "What follows, under the plans' own rules", the draft says `momentum` "becomes the starting point of a search for what holds instead, under its own preregistration".
- That clause is in PREREG-LAW-AUDIT-FINANCE-2026-11 (batch 1) only. PREREG-LAW-AUDIT-FINANCE-MORE-2026-11, which governs `momentum`, requires only the recording and the dated filing within seven days.
- It adds to what the plan requires and drops nothing, but the draft attributes it to the plan.
- What was done: reported to the owner; nothing changed by the reviewer.

**U1, not verified: the time of the owner's word ("01:5x Berlin, 'Run the finance audit'").**

- It is not in any public record.
- It is consistent with the push: the run was created at 00:58:39 UTC, which is 01:58:39 in Berlin.
- What was done: reported to the owner; nothing changed by the reviewer.

**U2, not verified: "matched before the push".**

- This describes a local action of the author.
- What was verified: the digests match the files at the pushed commit, and the job's own `check_frozen()` passed.
- What was done: reported to the owner; nothing changed by the reviewer.

**U3, not verified: that the controls were confirmed "before any verdict was read".**

- The code prints all verdicts at once, so the order in which a person read them leaves no record.
- Both controls held, so the order changes no outcome.
- What was done: reported to the owner; nothing changed by the reviewer.

**U4, not verified: that nothing forbidden was run, read or changed outside GitHub.**

- Only GitHub's branches, runs and commits can be checked, and they show nothing forbidden.
- Local or offline activity cannot be seen.
- What was done: reported to the owner; nothing changed by the reviewer.

**U5, not verified: the uploaded artifacts' contents.**

- `gh api .../actions/artifacts/<id>/zip` was refused by the network proxy ("no rule or network setting allows this host" for the blob store).
- The results were instead rebuilt from the job log and match byte for byte.
- What was done: reported to the owner; nothing changed by the reviewer.

**U6, not verified: the estimates and resampled percentiles themselves.**

- They were not recomputed from the panel. That would mean rerunning the frozen audit code, which needs numpy, scipy and pandas, so it was not run, as instructed.
- What was verified instead:
  - provenance, through the job's checksums and the log rebuild;
  - denominators, recomputed from the raw panel;
  - every widened interval and every verdict, recomputed from the recorded percentiles with the frozen rule.
- What was done: reported to the owner; nothing changed by the reviewer.

**Observations (not mismatches):**

- **O1. Canonical-spec warning.** Both run steps log `RuntimeWarning: Governance manifest is sealed to a different canonical-spec hash (a6d026f303a7…) than the one on disk (a8177b252d81…)`.
  - The level the audits use comes from `DIEBOLD_MARIANO_P_VALUE_THRESHOLD`, in a module that is not in either digest.
  - Its value at run time is recorded as 0.01 in both `results.json` files, as the plans fix.
  - The general CI job "Governance manifest covers the spec pin" also fails at 4a46dd31. Not investigated further.
  - What was done: reported to the owner; nothing changed by the reviewer.
- **O2. "488 of 692 assets" in the draft's check 4.** Both numbers are right, but 133 of the 692 columns have no bar in 2021–2025. The plan's base is 559 assets with a bar, which I reproduced.
  - Separately, the plan's 606,434 asset-days is the manifest's first-to-last span. The file holds 605,873 positive closes, which leaves 561 gaps.
  - What was done: reported to the owner; nothing changed by the reviewer.
- **O3. Wording differences that change nothing.**
  - The draft's check 6 says the taker check must read "at least 0.1", where plan 2 says "above 0.1". The value is 0.341 either way.
  - The draft says `flow`'s interval "reaches zero". It crosses zero, to +0.0025.
  - What was done: reported to the owner; nothing changed by the reviewer.
- **O4. The deadline has no anchor in the plans.** The plans say "within seven days" without saying from what. The draft uses "of the record, and by 8 December 2026 at the latest", which is the stricter reading and is consistent with the plans.
  - What was done: reported to the owner; nothing changed by the reviewer.
- **O5. Set edges in the verdict rule.** The frozen rule treats published-set edges as inclusive for `survives`, although plan 1's tail set is written (2, 5) and plan 2 says "wholly above". No interval bound lies on an edge, so no verdict is affected.
  - What was done: reported to the owner; nothing changed by the reviewer.

## Verdict

FAIL: two mismatches, neither of which changes any verdict, control, expectation score, checksum, digest or denominator. (1) Three interval bounds in the draft's tables (four cells) are 0.001 off `results.json` through double rounding of the log's 4-decimal printout: `tail`/`tail_cubic` low 2.172 should be 2.171, `random` high 1.036 should be 1.035, and `flow` high +0.003 should be +0.002. (2) "What follows" attributes to PREREG-LAW-AUDIT-FINANCE-MORE-2026-11 a rule it does not contain (`momentum` as the starting point of a new search under its own preregistration).

---

# Cold review, part 2: adversarial critique of the finance law audits (beyond the ten-point checklist)

- Reviewer: automated cold review by a fresh, zero-context general-purpose agent session of Claude (same model family as the plans' author, which was Claude Opus 5.5); launched by the author's session on the owner's instruction; it did not see the author's conversation or working copy
- Not an author of the plan: yes (this session); same model family as the author: yes. This is mechanical verification, not independent human review
- Commit reviewed: 4a46dd31aa430addac3b3381e11d6910fae5a377; run commit: 2fb2a9722ace603afb42f2111b46a27db4465305; date: 2026-12-01 (UTC)

## How this part was done

**Sources**

- Fresh shallow clones: `/tmp/coldreview2` at 4a46dd31 and `/tmp/coldreview2_run` at 2fb2a97. The author's working copy was not opened.
- The development panel and `manifest.json` were downloaded by their pinned paths at data commit a598b83c into `/tmp/coldreview2_data`. Their SHA-256 values match the ones the plans preregistered.
- No file named `panel_holdout*` was fetched, opened, hashed, decompressed or searched, and every grep excluded that name.
- Scripts are in `/tmp/coldreview2_scripts`. They use the Python 3 standard library only, run with `-I`.

**Data access, disclosed for the owner's records**

- The audit code was not rerun.
- On the development panel I read closes and volumes only for selection and data-hygiene counts:
  - which assets the 250-return rule removes;
  - zero returns;
  - wrapped tokens;
  - the `LUNA` column around May 2022.
- I deliberately computed no new versions of the audited numbers on the panel. Examples I did not compute: momentum with a skip day, or without each asset's first months. Such analyses would themselves be unregistered looks at this panel. They are suggested below as preregistered follow-ups.

**Scope**

- Every recomputed value below comes from the two `results.json` files, the frozen `POWER-…` files, or those counts.
- The two mismatches of part 1 (F1, F2) are not repeated here.

**Severity scale**

- **V**: would change a verdict under the frozen rule.
- **W**: would change a claim's wording in the draft or the record.
- **M**: minor.

Where a verdict would change only under a different but defensible rule, the finding says so and is graded by its effect under the frozen rule.

## Findings

### P2-1 (W). "Law 1 survives" cannot tell whether the tail exponent is below 5.

**Evidence**

- The plan defines a tail claim as true where the estimator's long-run value lies in the published set, not where the tail exponent does. See PREREG-LAW-AUDIT-FINANCE-2026-11.md, lines 139–142, and `scripts/run_law_audit_finance.py` `holds()`, lines 252–272.
- In the plan's own simulated world `tail_6`, the shocks have tail exponent 6, so Cont's range (2, 5) is false for the returns. Yet the number reads 2.684 and "survives" in 144 of 150 panels (`POWER-LAW-AUDIT-FINANCE-2026-11/summary.json`, `tail_6`; plan line 163). `tail_4` reads 2.526.
- The real reading is 2.681, the `tail_6` value to two decimals.
- With volatility moving, no simulated world brings the number near the upper edge 5. In practice the test can fail law 1 only from below, at about 2.

**Fix.** Word the result as what it is:

> The pooled Hill index over each asset's largest 5 % reads 2.68 (2.17 to 3.40), inside (2, 5). In this audit's simulations that reading arises for shock exponents from about 4 to 6, so it shows the tails are not heavier than about exponent 2.2. It does not show that the exponent is below 5.

The dated claim and the "control" role should say that they concern the estimator, not Cont's exponent.

### P2-2 (W). "It still lies below the inverse cubic range, as expected" (DRAFT.md line 40) reads the estimator as if it were the exponent.

**Evidence**

- In `all_hold`, the world where the inverse cubic law holds exactly (shock exponent 3, volatility moving):
  - the number reads 2.32;
  - law 1′ fails in 35 of 150 panels and never survives;
  - `holds()` marks 1′ as false there (summary.json; plan line 146).
- So "below [2.72, 3.13]" is what this estimator does when the cubic law is true. The plan says so itself (lines 256–260).
- By the plan's own mapping, the real 2.68 lies above every exponent-3 world with moving volatility (2.25 to 2.47) and equals the exponent-6 world (2.684). It is also close to exponent 3 with constant volatility (2.95). The reading is therefore ambiguous between "lighter tails" and "less clustering". It is not evidence of tails heavier than cubic.

**Fix.** Drop "below the inverse cubic range" as a substantive statement, or add the plan's caveat from lines 256–260 to the draft.

### P2-3 (W). The `momentum` "fails" verdict comes from the smaller coins and the first three years, but the draft states it without qualification.

**Evidence: subgroups.** From `results.json` (batch 2, `subgroups`):

| Part | Estimate | Interval | Verdict |
|---|---|---|---|
| Smaller half | −0.071 | [−0.102, −0.044] | fails |
| 2021–2023 | −0.068 | [−0.095, −0.042] | fails |
| Larger half (by median traded value) | −0.026 | [−0.059, +0.010] | not rejected |
| 2024–2025 | −0.027 | [−0.088, +0.030] | not rejected |

The subgroups are uncalibrated: the five-year factors were applied to fewer blocks. So these are indications, not verdicts.

**Evidence: years and look-backs**

- Yearly `momentum`: −0.085, −0.059, −0.065, −0.051, −0.006.
- The plan expected positive momentum to be "concentrated in the largest coins" (PREREG-…-MORE lines 47–48). Among the larger half, the data cannot tell.
- The number is an equal-weighted rank correlation over all pairs, with no skip day (plan line 97). The source's claim concerns quintile portfolio returns of coins above one million dollars of capitalisation, 2014–2018 (lines 30, 38–39, 295–298).
- The four look-backs are nearly equal: −0.047, −0.050, −0.054, −0.047. This suggests the reversal is not only the boundary day, but that was not tested.
- "Past winners earning less in the following week" (DRAFT.md line 71) describes returns. The output is a rank correlation.

**Fix**

- Word it as follows:

  > On this panel as a whole, 2021–2025, the one-to-four-week cross-coin rank correlation is negative (−0.050, widened interval [−0.079, −0.020]). The sign is reversed, mainly among the smaller half and in 2021–2023. Among the larger half and in 2024–2025 the data cannot tell.

- Preregister, before the dated filing, a version with a one-day skip and with each asset's first months removed.

### P2-4 (W). The negative `flow` is the daily return reversal seen through the same-day correlation, not an order-flow effect.

**Evidence**

- The pieces, from `results.json`:
  - `flow` −0.0148;
  - `flow_same_day` × `return_next_day` = 0.3407 × (−0.0497) = −0.0169;
  - `flow_partial` (imbalance against the next day's return, given the same day's return) +0.0022, interval [−0.0091, +0.0134].
- The same holds in every subgroup. For example, larger half: partial +0.0079, product −0.0139. 2021–2023: partial +0.0014, product −0.0292.
- The plan's expectation 7 gives a mechanism: "a day whose buyers were the aggressors is followed by a lower return" (lines 232–233). The partial correlation shows no such effect beyond return reversal. The plan foresaw this (lines 284–287).
- DRAFT.md line 72, "The estimate is negative, as expected", reads as support for the mechanism.

**Fix.** Report `flow_partial` beside `flow`. Say that the negative sign is accounted for by next-day reversal and that imbalance adds nothing measurable beyond it.

### P2-5 (W). Two of the four batch-2 "misses" are produced by the widening factor, not by the bootstrap.

**Evidence: unwidened percentile intervals** (`numbers.<n>.percentile`):

- `conditional` [+0.0028, +0.0192] would survive.
- `flow` [−0.0309, −0.0015] would fail.
- `random` [0.8447, 1.0005] includes 1 by 0.0005.

**Evidence: flip factors.** Recomputed with the frozen `stretched()` and `verdict()`:

- `conditional` survives below a factor of 1.43, against 1.8 used.
- `flow` fails below 1.12, against 1.3 used.

Both factors are the largest need over the calibration worlds, rounded up (PREREG-…-MORE lines 130–142): 1.80 to 1.8, and 1.28 to 1.3. Expectations 3 ("conditional survives") and 7 ("flow fails") are scored "missed" only because of that worst-case rounding. The frozen rule is preregistered, so the verdicts stand.

**Fix.** In the record, give each reading's unwidened interval and its flip factor, so that a reader sees which verdicts are decided by the calibration.

### P2-6 (W). The real panel lies outside the simulated worlds the widening factors were calibrated on.

**Evidence: interval widths**

- For 12 of the 13 distinct numbers, the real unwidened half-width is 1.25 to 2.45 times the largest mean half-width in any calibration world (`calibration.json` `mean_half_width` against `results.json` percentiles). Examples:
  - `cascade` 2.45×
  - `momentum` 2.28×
  - `independent` and `conditional` 2.17×
  - `leverage` 2.10×
  - `volume` 1.92×
  - `tail` 1.38×
- Only `gaussianity` is narrower, at 0.75×.

**Evidence: `gaussianity`**

- The real `gaussianity` (+0.0046) behaves like the stable-law worlds (+0.0000 to +0.0004).
- Every simulated world with moving volatility reads +0.021 to +0.040 and survives in 139 to 150 of 150 panels (`POWER-…-MORE/summary.json`).
- Yet the real tail index (2.68 > 2) rules out a stable law. The worlds do not reproduce the real dependence, which the plan already flags as the condition under which "the intervals are still too narrow" (PREREG-…-2026-11 lines 129–130).

**Evidence: margins of the decisive verdicts** (flip factor against factor used):

| Verdict | Flips at | Used |
|---|---|---|
| `tail` survives | 3.08 | 2.3 |
| `cascade` survives | 2.12 | 1.3 |
| `momentum` fails | 2.48 | 1.5 |
| `independent` fails | 3.33 | 1.3 |
| `still_heavy` survives | 4.78 | 1.6 |

`tail` has the thinnest margin, a factor of 1.34.

**Fix**

- State these margins in the record.
- For future audits, add calibration worlds matched to the real panel's interval widths, for example a stronger common factor or regime switches. Alternatively, check coverage on the real panel with a placebo (see P2-12).

### P2-7 (W). "The tail favours the published power-law form" (DRAFT.md line 35) rests on an unwidened interval from 8 blocks and on a test with no demonstrated specificity.

**Evidence**

- The test period, 2024-01-01 to 2025-12-31, has 731 days, which make 8 blocks (`block_index`).
- `form_tests()` does not widen its interval (`law_audit.py` lines 575–585).
- The form estimate is +0.0716 [+0.0385, +0.1050]. It would stop deciding at a widening of 2.16, less than the 2.3 the tail index itself needs.
- Every simulated world has power-law tails. Even the exponent-6 world favours the power law in 127 of 150 panels. The test's ability to favour an exponential tail was shown only on Laplace returns in a unit test (plan lines 190–192).

**Fix.** Word it as:

> The power-law tail fitted on 2021–2023 scores better on 2024–2025 than an exponential one, on an unwidened interval over 8 blocks. The test's specificity on market-like data is untested.

### P2-8 (W). Scoring `leverage` "held in sign only" (DRAFT.md line 43) still overstates.

**Evidence**

- The estimate is +0.0048, about 0.4 to 0.5 standard errors from zero (normal approximation from the percentile interval).
- Yearly values change sign: +0.024, −0.022, +0.023, +0.002, +0.005.
- The stopped-trading subgroup reads −0.004.
- Expectation 5 is a substantive claim about the market: "large gains are expected to be followed by at least as much volatility as large losses" (PREREG-…-2026-11 lines 205–206). A point estimate whose sign is a coin flip does not support it.

**Fix.** Score it "not decided: the estimate is +0.005 and indistinguishable from zero".

### P2-9 (W). The filings required by "What follows" are not operable as written.

**Evidence: no frozen code for short new data**

- Both plans require each fail or survive to be filed "about the same number, by the same frozen code, on bars from 2026-11-01 on, with the bound and the due date fixed at filing" (PREREG-…-2026-11 lines 217–223; PREREG-…-MORE lines 240–245). DRAFT.md lines 76–81 repeat this.
- The frozen widening factors were calibrated for five-year panels of 20 blocks. A few months of new bars give 1 to 3 blocks of 90 days. Below a tenth of resamples with a finite number, `interval()` returns no interval, and the verdict is `not_rejected`.
- So "the same frozen code" either cannot decide for years, or needs new settings that are not frozen.

**Evidence: free choices after the result**

- The bound and the due date are chosen at filing, after the result is known.
- For `momentum`, the yearly trend toward zero (−0.085 to −0.006) makes a short-horizon outcome foreseeable.

**Fix.** Before filing, fix and record:

- the block size and minimum length for the new data;
- the widening to be used;
- the bound, which should be the published set;
- the due date.

Otherwise the filings are claims whose terms were chosen with the result in hand.

### P2-10 (M). The `gaussianity` design overstates what it separates, and the draft omits the implication.

**Evidence**

- The plan says the audit "separates Cont's claim from Mandelbrot's stable hypothesis by 'survives' against 'not rejected'" (PREREG-…-MORE lines 183–187).
- But `holds()` counts `quiet_tail_1.7` (Student-t shocks with 1.7 degrees of freedom, so infinite variance and in a stable law's domain of attraction) as a world where aggregational Gaussianity is true (`law_audit_more_worlds.py` lines 191 and 207–208). There the number reads +0.034 and survives in 139 of 150 panels.
- So the test separates exact stable draws from everything else at a one-week horizon. It does not separate finite from infinite variance, and the power line "failed in 0 of 1,950; survived in 1,922" (line 165) counts those 139 panels as correct.
- On the real panel the result is "not rejected", the pattern the plan associates with a stable law. The draft is silent on this.
- Even a 28-day sum leaves 4.2 % of moves "large", against 0.7 % for a normal (`share_month`).

**Fix.** Add one sentence to the record, and correct the plan's power accounting in the record. No verdict depends on it.

### P2-11 (M). With multiple comparisons, `tail` survives only narrowly.

**Evidence**

- There are 14 verdicts at 1 % each, with no correction. The plans disclose this (PREREG-…-MORE lines 290–292).
- Two-sided z thresholds for a family-wise level of 1 %:
  - 2.58 for 1 verdict;
  - 3.38 for 14;
  - 3.89 for 98 (the 14 plus the 84 subgroup verdicts the record will report).
- z-equivalents of the decisive verdicts, computed as z99 × flip factor / factor used:
  - `tail` 3.45
  - `cascade` 4.20
  - `momentum` 4.26
  - `independent` 6.60
  - `still_heavy` 7.70
- All hold under Bonferroni for 14. `tail` would not be decisive if the subgroup verdicts were counted. These are normal approximations to skewed percentile intervals.

**Fix.** Report these margins and warn against reading the 84 subgroup verdicts as findings.

### P2-12 (M). The controls test only sensitivity to huge effects, not specificity.

**Evidence**

- `independent` fails at a z-equivalent of about 6.6, and `volume` survives by a wide margin.
- In the plan's simulations both pass in every panel where volatility moves: 2,550 of 2,550 and 2,400 of 2,400 (plan lines 170–172).
- So "controls behave" was nearly certain and says nothing about false verdicts on real data. `still_heavy` "is nearly a check" (PREREG-…-MORE lines 293–294).

**Fix.** For later audits, add a placebo on the real panel in which the null is true by construction while magnitudes and clustering are kept. For example:

- randomise the sign of each asset-week's returns for the sign claims (`momentum`, `flow`, `asymmetry`, `leverage`);
- check that such placebos are `not_rejected` at the nominal rate.

### P2-13 (M). Non-stationarity.

**Evidence**

- Many yearly values trend:
  - `independent` 0.225 to 0.082;
  - `return_next_day` −0.095 to −0.019;
  - `momentum` −0.085 to −0.006;
  - `flow` −0.025 to +0.003;
  - `conditional` 0.030 to 0.003;
  - `coarse_to_fine` 0.389 to 0.113.
- Resampling 90-day blocks as exchangeable treats a drifting process as stationary. The pooled 2021–2025 verdicts therefore weight the early regime heavily. PREREG-…-MORE lines 280–283 concede that an interval "is about these five years".

**Fix.** Put the yearly table in the record, and state every verdict as "pooled over 2021–2025".

### P2-14 (M). One ticker is not always one asset.

**Evidence: renames and mergers**

- At least 7 of the 123 assets in the runner's "stopped_trading" subgroup are renames or mergers, not failures: MATIC→POL, FTM→S, RNDR→RENDER, MKR→SKY, EOS→A, AGIX→FET and OCEAN→FET (`manifest.json` first and last bars).
- The subgroup label overstates delisting.

**Evidence: a reused symbol**

- The `LUNA` column joins Terra up to 2022-05-13 and Terra 2.0 from 2022-05-31. It includes log returns of −2.79, −8.12 and −1.86, with one whole-period normalisation and one tail threshold for two tokens.
- Terra 2.0's listing days are not skipped, because `SKIP_FIRST` applies once per column.
- An 18-day gap prevents a return across the switch.

**Evidence: duplicates and data quality**

- Wrapped or staked duplicates of other assets (WBTC, WBETH, BNSOL) enter as separate assets. The builder excludes only pegged bases and leveraged tokens (`build_point_in_time_crypto_panel.py` lines 58–66).
- Exchange volume and taker data may include wash trading. This is unstated, and bears on `volume` and `flow`.
- The effect on the pooled numbers is small: a handful of the 488 assets.

**Fix**

- Add a rename and reuse map to the builder.
- Exclude wrapped duplicates.
- Relabel the subgroup "last bar more than 30 days before the end".

### P2-15 (M). Post-listing dynamics are removed for 5 days only.

**Evidence**

- Each asset's first 5 returns are dropped (`law_audit.py` line 89).
- Exchanges tend to list coins after run-ups elsewhere. A post-listing drift common to new listings would feed cross-coin reversal (`momentum` < 0) and the tail.
- I did not test this, to avoid an unregistered analysis.

**Fix.** Preregister a sensitivity analysis that drops each asset's first 30 and 90 days.

### P2-16 (M). Hill index: a single threshold, pooled over heterogeneous assets.

**Evidence**

- The pooled index mixes the larger half (2.90) and the smaller half (2.52). The positive tail (2.49) and the negative tail (2.91) differ.
- The index is not the tail of any one asset, and it is given at one threshold, 95 %, only.

**Fix.** Report the index at several thresholds (90, 97.5 and 99 %), and the distribution of per-asset indices.

### P2-17 (M). Choice of published sets.

**Evidence**

- `tail_cubic` uses the union of the two tails' estimates ± 1 standard error, giving [2.72, 3.13]. At ± 2.576 standard errors it would be [2.53, 3.18]. The verdict is `not_rejected` either way.
- The single-value sets {1} and {0} can never "survive", so `random` can at best be not rejected (disclosed, plan line 86).
- `momentum`'s "above 0" is applied to a different statistic and universe than the source's 3 % a week (P2-3).

None of these changes a verdict.

**Fix.** Say in the record how each set was built.

### P2-18 (M). `cascade`: the sign is robust, but the size and the mechanism are not established.

**Evidence**

- `cascade` is positive in all 5 years (+0.067 to +0.162). It survives in 5 of 6 subgroups; 2024–2025 is not rejected at +0.086.
- At 0.105 it is 3.6 times the strongest simulated mechanism (+0.029, PREREG-…-MORE line 193).
- Both of its parts fall about threefold over the period: `coarse_to_fine` 0.389 to 0.113, and `fine_to_coarse` 0.323 to 0.042.
- Using it as a "control for later searches" assumes it is stable.

**Fix.** Claim the sign only: "Müller et al.'s asymmetry holds in sign on this panel". Do not claim the heterogeneous-horizon mechanism.

### P2-19 (M). Selection by the 250-return rule: nothing material; one inaccurate plan sentence.

**Evidence: the 250-return rule**

- Of the 559 assets with a bar, 71 are excluded:
  - 64 were first listed after 2025-04-01;
  - 7 had stopped trading.
- Stopped assets are 25.2 % of the 488 that enter and 23.3 % of all 559. The rule does not bring back survivorship bias in any material way.

**Evidence: zero returns and missing bars**

- Zero returns are 0.73 % of the 593,331 cells. One asset, BTTC, has 22.6 % zero returns, from the price tick size.
- Zero-volume cells: 2.
- So the plan's sentence "a day without trades counts as a zero return" (PREREG-…-2026-11 lines 274–275) barely applies. The 561 missing bars inside assets' first-to-last spans remove returns rather than give zeros (builder line 26: "A pair with no bar on a date has empty cells there").

**Fix.** Correct that sentence in the record.

## By category

1. **Unstated assumptions.** Covered by:
   - P2-6: the simulated dependence is like the real one, and the data say otherwise;
   - P2-9: the five-year calibration carries over to short new data;
   - P2-13: blocks are exchangeable over a drifting period;
   - P2-14: one ticker is one asset;
   - P2-15: listing effects end after 5 days.
2. **Denominator or selection bias.**
   - P2-19: the 250-return rule, nothing material;
   - P2-14: renames, a reused symbol, duplicates;
   - P2-3: equal weighting lets the smaller half drive `momentum`;
   - P2-16: pooling of the Hill index;
   - P2-17: how the published sets were built.
   
   Survivorship proper: nothing material found.
3. **Verdicts against stated consequences.**
   - P2-1: a "survives" from a test that cannot fail from above is made a control and a claim;
   - P2-9: filings that are not operable;
   - P2-18: `cascade` used as a control.
   
   Part 1's F2 is not repeated.
4. **Claims beyond the raw outputs.**
   - P2-2: the cubic range;
   - P2-3: "past winners earning less";
   - P2-4: `flow` "as expected";
   - P2-7: the form test;
   - P2-8: `leverage`;
   - P2-10: the omitted `gaussianity` implication.
5. **Weaknesses of the frozen rule.**
   - P2-5: verdicts decided by worst-case widening;
   - P2-6: calibration outside the data;
   - P2-7: unwidened form tests over 8 blocks;
   - P2-10: truth labelling;
   - P2-11: multiple comparisons;
   - P2-12: controls without specificity.
   
   No coding error was found in `verdict()`, `stretched()`, the momentum windows (adjacent, no overlap), the `cascade` shift, or the `flow` lag.
6. **What a hostile referee would raise.** All of the above, chiefly P2-1, P2-3, P2-4, P2-6 and P2-9, and also:
   - P2-15: post-listing drift;
   - P2-16: Hill threshold sensitivity;
   - P2-14: exchange volume quality;
   - the absence of economic magnitudes, which is disclosed as "not a trading claim".

## Counts

- Would change a verdict under the frozen rule: 0. Conditional and flow would flip with unwidened intervals (P2-5). `tail` would flip with a widening above 3.08 (P2-6), or would stop being decisive under a correction that counts the subgroup verdicts (P2-11).
- Would change a claim's wording: 9 (P2-1 to P2-9).
- Minor: 10 (P2-10 to P2-19).
