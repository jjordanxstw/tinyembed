# 1. Record architecture decisions

- Status: Accepted
- Date: 2026-12-04

## Context

Important design decisions need to be written down together with their
context and consequences, so later changes can be made on purpose instead of
by guesswork.

## Decision

We use Architecture Decision Records (ADRs), as described by Michael Nygard.

- Each ADR is a short Markdown file in `docs/adr/`, numbered in order and
  based on [template.md](template.md).
- A new ADR starts as **Proposed** and becomes **Accepted** once the decision
  is implemented.
- ADRs are never deleted. A replaced decision is marked
  **Superseded by ADR N**.

## Consequences

Design discussions end with a written outcome, and anyone reading the code
can find out why it is shaped the way it is.
