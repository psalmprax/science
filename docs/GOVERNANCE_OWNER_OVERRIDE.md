# Owner-Authorized Governance CI Override

**Status:** Active for one exact revision, by explicit repository-owner instruction.

## Decision

The repository owner has authorized the current canonical specification and discovery-check thresholds to proceed through the CI drift gate without waiting for the registered trustees to re-sign.

This is an owner policy decision, not a cryptographic trustee ceremony. The existing governance manifest, trustee roster, quorum and historical transparency log are left unchanged.

## Exact scope

- Canonical specification: `a8177b252d81bf5a60fb58916dc850f323810c11434536dd2c5ab0f2a8f37329`
- Discovery checks: `60eabf58a23c9f2d366d45875e427999bb34c4086cb74107caf9dabd7bb220d0`
- Historical manifest digest: `a6d026f303a77cbb2f1dd5f8a74c394dd09f8139d811a9bfe4142c82063f6d47`

The machine-readable authorization is `specifications/governance_owner_override.json`. The CI drift checker validates every digest above. A change to either pinned specification or the historical manifest anchor invalidates this override and requires a new owner decision.

## What this override does

- Allows the governance *CI drift gate* to pass for the exact digests above.
- Records that the repository owner, rather than the trustee quorum, authorized this exception.
- Keeps the old trustee signatures and transparency log intact.
- Makes the exception visible in CI output.

## What this override does not do

- It does not create, forge, reuse or claim trustee signatures for the revised files.
- It does not make the old manifest cryptographically certify the new specification.
- It does not bypass runtime `enforce_preregistration_governance` checks.
- It does not authorize any future specification or threshold change.
- It does not alter the trustee roster or quorum.

The distinction is deliberate: the owner can authorize repository policy and CI progression, while cryptographic verification continues to report the historical trustee certification accurately.

## Reversal

The owner can revoke this exception by deleting `specifications/governance_owner_override.json` and restoring the strict CI gate. Any future extension must be separately authorized and must pin its exact scope.
