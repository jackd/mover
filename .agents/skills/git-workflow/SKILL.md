---
name: git-workflow
description: >-
  Use when creating branches, staging changes, or making git commits in the
  mover repository to enforce repo-local identity, workspace boundaries, and
  Conventional Commits.
---

# Git Workflow for `mover`

Follow this procedure whenever committing or managing branches in this repository.

## Rules

1. **Repo-local identity only:** Never use `git config --global` and never inspect global git config files outside the repo root.
2. **Required identity:** `Dominic Jack <thedomjack@gmail.com>`.
3. **Conventional Commits:** Prefix commit subjects with `feat`, `fix`, `docs`, `research`, `bench`, `refactor`, `test`, or `chore`.

## Checklist Before Committing

1. Verify repo-local git identity:
   ```bash
   git config --local user.name
   git config --local user.email
   ```
   Expected output: `Dominic Jack` and `thedomjack@gmail.com`. If missing, set them with `git config --local`.
2. Run quality gates (when tools & relevant files exist):
   - Hygiene & formatting: `prek run --all-files`
   - If Python files changed: `uv run ruff check . && uv run ruff format --check . && uv run ty check` (note: `ty` is intentionally not in `prek`)
   - Relevant test suites (`uv run pytest`, Mojo tests)
3. Inspect status and diff:
   ```bash
   git status
   git diff --stat
   ```
   Confirm no scratch files (`.mover-cache/`, `tmp/`, stray `.ll`/`.s`/`.o` files) are staged.
4. Stage intentional files explicitly (`git add <paths>`) rather than blindly running `git add -A` when scratch outputs exist.
5. Commit with a clear Conventional Commit message:
   ```bash
   git commit -m "<type>(<optional-scope>): <imperative summary>"
   ```
6. Verify the commit author and clean working tree:
   ```bash
   git log -1 --format="%an <%ae> — %s" && git status -s
   ```
