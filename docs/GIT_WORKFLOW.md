# Role 3 Git workflow

The contribution targets the existing `feature/role3-baseline-integration` branch
and PR #2, with `main` as the PR base. The local preparation branch is
`codex/role3-workflow`; it contains the original Role 3 history plus current main
and the finalized workflow/results.

Before publishing, review `git status`, run tests and the handoff verifier, and
commit reviewed changes. Publish without force:

```bash
git push origin HEAD:feature/role3-baseline-integration
```

This updates PR #2. It does not merge into main. If the remote has advanced,
fetch and inspect the new commits before integrating; never force-push over a
teammate's work. After review, the team can merge the PR normally.

Future integration uses `git fetch origin` followed by `git merge origin/main`
on the contribution branch. Resolve conflicts by preserving required changes
from every role, then rerun tests.

Keep raw ECG/full processed data and arbitrary run folders out of Git. The small
shared sample and compact `results/role3/` handoff, including its explicitly
allowed selected checkpoint, are intentional tracked artifacts.
