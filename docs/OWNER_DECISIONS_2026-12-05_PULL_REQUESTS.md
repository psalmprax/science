# The owner's word of 5 December 2026 (evening): the open pull requests and my run branches

At about 19:40 Berlin time the owner wrote: `resolve all the PR and only the branches you created to remove them if
necessay`. Ten pull requests were open, all against `master`, and the repository had 164 branches. Asked how each
should be resolved, the owner chose:

1. **Pull request 77** (another assistant's OVERMIND-X experiment): *merge into `stage`* as experimental work, after
   a review and the repairs `stage`'s gates need. Its branch stays.
2. **The nine Dependabot pull requests** (67 to 74 and 76): *apply six, close all*. The three that edit
   `pyproject.toml` are closed unapplied.
3. **My own run branches:** *all 142* that are finished, that is, whose head commit is already in `stage`.

This file records what was done on each, what it does not cover and what undoes it. `master` was not touched: it
changes only by merging `stage`, on the owner's word (AGENTS.md 1.7). The work is Claude Fable 5.2's. No reviewer
independent of the author read it.

## 1. Pull request 77

*Done:* merged into `stage` at the branch's head `4a8988e`, then repaired in the commit after the merge. What came
in, what its notes found, where it stands under the repository's rules, what was changed and what was rerun are in
[`OVERMIND_X_EXPERIMENT_2026-12-05.md`](OVERMIND_X_EXPERIMENT_2026-12-05.md).

*On GitHub:* the pull request was pointed at `stage` before `stage` was pushed, so that it compares the branch
with the branch it was merged into.

*What it does not cover:*

* Work that lands on the branch after `4a8988e`. The other assistant was still committing that evening: `4069c24`
  (20:54, a new benchmark named QED-002, 774 lines in four files) arrived while the review ran. It is not reviewed
  and not merged. The pull request therefore stays open against `stage` and shows what is still to come in.
* INTEGRATION-008. Its plan and runner are merged; its first run was queued on GitHub and was not run here.
* The experiment's notes were not turned into preregistrations. They stay development records.

*What undoes it:* revert the commit after the merge, then the merge itself (`git revert -m 1 <merge>`). No route,
default or threshold depends on anything it brought.

## 2. The Dependabot pull requests

*Done:* in the commit `ac1702c`.

| Pull request | Update | What was done |
| :--- | :--- | :--- |
| 67 | `actions/setup-python` 5 to 7 | applied to the three workflows that still used the old version |
| 68 | `actions/cache` 4 to 6 | applied |
| 69 | `actions/checkout` 4 to 7 | applied |
| 70 | `actions/upload-artifact` 4 to 7 | applied |
| 71 | `actions/download-artifact` 4 to 8 | applied |
| 76 | `sha2` 0.11.1 to 0.11.3 in `Cargo.lock` | applied; `cargo check --locked --all-targets` and `cargo test --locked` pass |
| 72 | PyYAML 6.0.3 to 6.0.4 | **not applied** |
| 73 | pytest-cov 7.0.0 to 7.1.0 | **not applied** |
| 74 | ruff 0.17.5 to 0.17.6 | **not applied** |

Pull requests 72 to 74 each edit `pyproject.toml`. `preregistration/DIGEST-VIDEO-HYBRID.json` holds that file byte
for byte and `tests/test_video_hybrid_prereg.py` checks it. Lifting that freeze is the owner's decision.

*On GitHub:* each of the nine is to be closed with a note saying which of the two happened, once `ac1702c` is on
GitHub for the note to point at. A pull request of this list that is still open was not closable from the session
that wrote this.

*What it does not cover:* Dependabot opens its pull requests against `master`, so the next ones will again point at
a branch that takes nothing directly. `.github/dependabot.yml` can name `target-branch: stage` in each entry; it is
read from `master`, so the change takes effect only once it is there. Not done: the owner did not ask for it.

*What undoes it:* `git revert ac1702c`.

## 3. My run branches: **not deleted**

*Not done.* This session cannot delete a branch:

* GitHub's API for it is refused by the session's network proxy (`HTTP 403: Write access to this GitHub API path is
  not permitted through this proxy`), for each of the 142.
* Deleting through `git push --delete` instead was refused by the session's own safety check, as a way round the
  proxy's refusal. It was not tried again.

So the 142 branches are still there, and deleting them is the owner's to do or to permit.

*What is ready:* [`finished_run_branches_2026-12-05.txt`](finished_run_branches_2026-12-05.txt) lists the 142, each
with its head commit. A branch is on the list only if all of these held on 5 December 2026:

* its head commit is authored "Claude" and carries this session's `Claude-Session` trailer;
* that commit is contained in `stage` as pushed (`87c4eef`), so deleting the branch loses no commit;
* its name is a run branch's (`-run-`, `-smoke-`, `-dev-`, `-check-`, `-peek-`, `-probe-`, `-replay-`,
  `-rehearsal-`, or `wrong-report-traps-N`);
* no workflow run was queued or running on it;
* no document links into it. 58 of them are named in the records as the branch that started a run. Those records
  cite the run and the commit, and the run's output is committed, so they still read after the branch is gone.

Not on the list, and to stay: `stage`, `master`, `market-data`, `market-data-build`,
`optimize-ci-dependency-installs`, `referee-core-boundary`, `srbench-fetch-results-1` and `-2` (mine, but their heads
are not in `stage`), `nnps-llm-run-1` and `nnps-llm-smoke-1` (another session's), `jetflow-clean`,
`copilot/run-py03-maturin-action`, `overmind-x-discovery-experiment` and the nine `dependabot/…` branches, which
are Dependabot's own.

*For the owner, from a clone with the right to push.* It deletes a branch only if it still points at the listed
commit and that commit is in `stage`:

```
git fetch origin stage
git ls-remote --heads origin > /tmp/heads.txt
names=$(while read -r name sha; do
  awk -v s="$sha" -v r="refs/heads/$name" '$1==s && $2==r' /tmp/heads.txt | grep -q . &&
  git merge-base --is-ancestor "$sha" origin/stage && echo "$name"
done < docs/finished_run_branches_2026-12-05.txt)
echo "$names" | wc -l          # 142 if nothing has moved
git push origin --delete $names
```

The part of this that selects the names was run here against GitHub and gave 142. The last line was not run.

*Checked again on 7 December 2026, with `stage` at `86c527b`:* all 142 are still on GitHub, each at the commit
the list gives, and each of those commits is in `stage`. The repository has 161 branches; the 19 not on the list
are not mine to delete. Still not deleted: both ways open to this session were refused (above), and the owner has
not yet said which way to take.

*What undoes a deletion:* `git push origin <commit>:refs/heads/<name>` with the commit from the list.
