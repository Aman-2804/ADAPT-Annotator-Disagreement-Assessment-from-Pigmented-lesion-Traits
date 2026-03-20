# Contributing Guide

## Purpose

This repository is organized for a course project with multiple collaborators working in parallel. Keep changes scoped, attributable, and easy to review.

## Working Agreement

- Pick up work from an assigned GitHub issue.
- Keep each pull request focused on one issue or one coherent subtask.
- Reference the issue number in branch names, pull requests, and commits when practical.
- Do not widen issue scope silently. Open a follow-up issue if work expands materially.

## Branching

- Base work on `main`.
- Use short descriptive branches such as `issue-7-repo-bootstrap` or `issue-12-resnet-training`.
- Avoid rebasing shared history after others may have based work on it.

## Commits

- Write informative commit messages.
- Prefer commits that describe a real unit of progress.
- Do not use placeholder commit messages such as `fix`, `update`, or `stuff`.

## Pull Requests

- Summarize what changed and why.
- Link the GitHub issue.
- Note any assumptions, follow-ups, or missing validation.
- Include command examples or screenshots when the change affects user-facing workflow or outputs.

## Repository Hygiene

- Do not commit datasets, model checkpoints, or generated experiment outputs.
- Do not commit editor folders, local virtual environments, or machine-specific config.
- Keep large binary artifacts out of the repository unless they are essential project references already agreed on by the team.

## Directory Contract

- `src/`: reusable code, training logic, evaluation logic, and CLI entrypoints.
- `scripts/`: setup or maintenance scripts that are not part of the importable package.
- `docs/`: planning docs, workflow docs, experiment notes, and other human-facing documentation.

If a new top-level directory is needed, document its purpose in the README in the same change.

## Documentation Standard

When you introduce a new workflow, script, or file convention:

- update the README if it affects project usage,
- update issue threads with any changed assumptions,
- add short doc comments only where code behavior is not obvious.

## Reproducibility Standard

- Prefer deterministic defaults where practical.
- Save metrics and artifacts in documented locations.
- Keep training and evaluation interfaces scriptable instead of notebook-only.
- Record hyperparameters and dataset assumptions in versioned files or issue comments.
