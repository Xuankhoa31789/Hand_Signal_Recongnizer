# START HERE

This folder (`docs/`) is the project's document store. Anything you put here
can be read by Claude Code when you open this repo.

## Using Claude Code with this project

1. Install Claude Code and open this folder as the working directory.
2. Claude automatically reads `../CLAUDE.md`, which points it at these docs.
3. To give Claude a new document, **copy the file into `docs/`** and say:
   > "read docs/<filename>"
   You don't need to paste the contents into the chat.
4. Useful prompts once set up:
   - "read docs/report_outline.md and draft section P2 from our notes"
   - "run src/train.py and put the real accuracy + confusion matrix into the report"
   - "add an 'ok' gesture end to end"

## Files here

- `assessment.md` — the brief, summarised (dates, rubric, what to submit).
- `Assessment_26_27_AIProject.pdf` — the original brief.
- `topic.md` — Topic 3 spec and how we meet each requirement.
- `report_outline.md` — 2500-word report skeleton mapped to P1–P5.
- `slides_outline.md` — 15-minute presentation outline.

## Reminder on integrity

The report is written by the team and is plagiarism-checked. Claude can help
with structure, explanations, and the code — but the experimental results
(accuracy, confusion matrix) must come from running the code on your own data,
and the prose must be yours.
