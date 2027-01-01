---
name: gpt-engineering
description: Use when adding or changing a GPT-20M component (attention, feed-forward, transformer block, model, training, evaluation, checkpoints, generation) to follow the project's build and verification steps.
---

# Building a GPT-20M component

Project rules are in `GPT-20M/CLAUDE.md`. This is the procedure per milestone.

1. Read the roadmap in `GPT-20M/README.md`. Build only the next milestone.
2. Explain the idea, the math and the tensor shapes to the owner. Agree the
   public interface before writing code.
3. Write failing tests, then the code.
4. Run the commands in `CLAUDE.md`. Report real output.
5. Update `README.md`, `docs/how-it-works.md` and `HANDOFF.md`.
6. Show the diff for review. Commit after approval.

## Tests every component needs

- Output shape and dtype.
- Values checked against a small case worked by hand.
- Invalid input raises a clear error.
- Gradients reach every parameter and are finite.
- Same seed gives the same result.

## Extra checks

| Component | Check |
| --- | --- |
| Causal attention | Changing a future token leaves earlier outputs unchanged |
| Multi-head attention | `d_model` divisible by heads; attention weights sum to 1 |
| Full model | Exact parameter count asserted in a test |
| Training | Can overfit one small batch; seed and config saved; loss logged |
| Checkpoints | Save then load gives identical outputs and resumes training |
| Data | Train and validation do not overlap; same tokenizer for both |
