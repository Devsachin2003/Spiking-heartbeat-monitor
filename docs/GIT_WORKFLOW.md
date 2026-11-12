# Working with your teammate's branch

Your original project folder is untouched. The current main-based checkout is:

```text
/Users/dev_sachin.sg/Documents/Codex/2026-11-11/c/work/role3/Spiking-heartbeat-monitor-main
```

It has branch `feature/role3-baseline-integration`, based on `main` commit
`4261abe`, which includes the teammate's shared trainer. Do not create the
branch again in this checkout.

## What the commands mean

| Command | Effect |
| --- | --- |
| `git clone URL` | Creates a new local repository from the remote. |
| `git fetch origin` | Downloads remote commits and updates `origin/...` references without merging into your files. |
| `git switch BRANCH` | Changes which local branch you work on. Check/save your work first. |
| `git pull --ff-only origin BRANCH` | Fetches and advances the current branch only if no merge is needed. Use this when already on the intended branch. |
| `git merge origin/BRANCH` | Combines that fetched branch into your current local branch. |
| `git push -u origin BRANCH` | Publishes your local branch to GitHub. This has not been done. |

A branch does not separately store uncommitted changes. Commit reviewed work
before switching or merging. `fetch` is the safe first step for inspecting updates.

## Save the work prepared here

Run these yourself when you have reviewed the files and are ready to commit:

```bash
cd '/Users/dev_sachin.sg/Documents/Codex/2026-11-11/c/work/role3/Spiking-heartbeat-monitor'
git status --short
git branch --show-current
python3 -m pytest -q -p no:cacheprovider
git add .gitignore README.md baseline.py baseline_train.py requirements.txt requirements_role3.txt configs notebooks tests README_ROLE3.md docs verification
git diff --cached --stat
git diff --cached
git commit -m "Integrate Role 3 baseline with shared training interface"
```

Expected current branch: `feature/role3-baseline-integration`. Review staged files before
committing. Do not stage ECG datasets or model checkpoints; `data/`, `runs/` and
weight files are ignored. Source checks/tests may be committed; medical data
and large run artifacts should use the team's agreed separate storage.

## Bring in later teammate changes

Once your work is committed and `git status` is clean:

```bash
git fetch origin
git log --oneline HEAD..origin/main
git diff HEAD...origin/main
git merge origin/main
python3 -m pytest -q -p no:cacheprovider
```

Stay on your baseline branch for this merge. It brings later main updates into
your contribution without changing the remote branch. Inspect new Role 1 files
when that teammate supplies their actual branch name; do not guess its name.

If conflicts occur, `git status` lists them. Read each conflict and preserve the
needed work from both contributors, remove conflict markers, rerun tests, stage
the resolved files and run `git merge --continue`. Avoid blanket “ours/theirs”
resolution. If uncertain, `git merge --abort` cancels the in-progress merge;
starting with a clean committed tree makes this much safer.

## Update from main later

After committing your work and with a clean working tree, run:

```bash
git fetch origin
git merge origin/main
python3 -m pytest -q -p no:cacheprovider
```

This brings later main changes into your baseline branch. `git pull origin main`
would also merge into whichever branch is checked out, so confirm your branch
first. Resolve any conflicts by reviewing both contributors' changes.

## Publish and merge when the team is ready

To publish the reviewed Role 3 branch:

```bash
git push -u origin feature/role3-baseline-integration
```

Open a GitHub pull request. The shared trainer is already merged into `main`, so target `main` as the PR base.
The PR diff should contain only Role 3 files and the README/gitignore changes.

A pull request lets your teammate review and merge the code. After the agreed PR
is merged into main, update your local main:

```bash
git fetch origin
git switch main
git pull --ff-only origin main
```

If no local `main` exists yet, use `git switch --track origin/main` instead of
`git switch main` the first time. If Git reports divergence, inspect it rather
than using a force push or hard reset. Do not delete the baseline branch until
its changes are safely integrated.
