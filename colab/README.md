# Mentra handoff — what you do in Colab

This folder is everything you need to run the finished Mentra model in Google
Colab. **No coding is needed.** You just run cells.

## The 4 files

| File | What it is |
|---|---|
| `mentra-final.pt` | The trained student (the neural network's weights). |
| `settings.json` | The settings: which model file, what questions to ask, answer length. |
| `run_mentra.py` | One script that loads the model and prints its answers. You don't edit it. |
| `RESULT.md` | The result sheet — what Mentra learned and what it did not. |

## What you actually do in Colab (3 steps)

**Step 1 — open a notebook and install the library once.**
New Colab notebook → first cell:
```
!git clone -q https://github.com/Orchard254/Mentra-Ai.git
%cd Mentra-Ai
!pip -q install -e .
```
Run it (Shift+Enter). This fetches the project code that knows how to read the model.

**Step 2 — upload this folder's 3 files.**
In the notebook's file panel (left side), upload `mentra-final.pt`, `settings.json`,
and `run_mentra.py` into the `Mentra-Ai` folder. (If you put the whole handoff
folder on Google Drive, you can instead mount Drive and copy them over.)

**Step 3 — run Mentra.**
Next cell:
```
!python run_mentra.py --settings settings.json --checkpoint mentra-final.pt
```
Run it. You'll see:
- the model file's SHA-256 (a security check — it must match `settings.json`),
- a **stable weight digest** (also checked against `settings.json`; unlike the
  old hash this works on any PyTorch version),
- the weights ID and lesson name,
- each question and Mentra's answer.

If you see `FILE SHA MISMATCH`, you uploaded the wrong file. If you see
`WEIGHT DIGEST MISMATCH`, the file is corrupt. Both mean re-upload
`mentra-final.pt` from `output/handoff/`.

That's it. You are done.

## What you should expect
Mentra answers only the kind of request it was taught, in the format it was
taught. The example questions are "Write a short SMS to <person> about <thing>."
and it replies "Hello <person>, the <thing> is good. Thank you." It fills in new
names and topics it never saw — that is the learning that was verified.

It now answers from a plain request plus a newline — no `Student:` cue is added.
If you ask something in a different format, it may give a mixed or wrong answer.
That is a known limit, written down in `RESULT.md` — not a mistake in your setup.

## If something fails
- **"sha mismatch"** → you uploaded a different/wrong `mentra-final.pt`. Re-upload the one from this folder.
- **"no module named mentra"** → Step 1 didn't finish. Re-run the install cell.
- **file not found** → the 3 files must be in the same folder you `cd`'d into.

## Changing the demo (optional)
Open `settings.json`. The `prompts` list is the questions it asks. Edit those
strings (keep the same "Write a short SMS to … about …" shape) and re-run Step 3.
