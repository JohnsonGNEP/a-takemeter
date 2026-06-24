# TakeMeter

TakeMeter is a text classifier for `r/nba` discourse quality. It classifies comments into three labels: `analysis`, `hot_take`, and `reaction`.

## Milestones Implemented

- Milestone 1: Chose `r/nba` as the community and defined a 3-label taxonomy grounded in how NBA fans separate real analysis from takes and reactions.
- Milestone 2: Wrote `planning.md` with community rationale, label definitions, edge-case rules, data plan, metrics, success criteria, and AI tool plan.
- Milestone 3: Collected 210 public Reddit comments and saved a balanced labeled CSV at `data/takemeter_rnba_labeled.csv`.
- Milestone 4: Ran the Groq zero-shot baseline on the locked 32-row test set and saved the results in `reports/baseline_results.json`.
- Milestone 5: Fine-tuned `distilbert-base-uncased` locally, selected the best checkpoint by validation macro-F1, and saved outputs in `models/takemeter-distilbert/` and `reports/`.
- Milestone 6: Completed the two-model evaluation report, saved both JSON reports, generated `reports/confusion_matrix.png`, and added a Streamlit interface.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Collect/rebuild the dataset:

```powershell
python src\collect_and_label.py
```

Train the classifier:

```powershell
$env:MPLCONFIGDIR='E:\Project\TakeMeter\.matplotlib'
.\.venv\Scripts\python.exe src\train.py --epochs 8
```

Run the Groq baseline after adding your key:

```powershell
$env:GROQ_API_KEY='your-key-here'
.\.venv\Scripts\python.exe src\groq_baseline.py
```

Run the interface:

```powershell
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

## Community And Labels

`r/nba` is active, public, and full of comments that vary from tactical breakdowns to emotional post-game jokes. The distinctions matter because fans often argue about whether a comment is real basketball reasoning or just a take.

| Label | Definition | Example cue |
| --- | --- | --- |
| `analysis` | Structured basketball argument using evidence, causal reasoning, stats, tactics, or concrete comparison. | Discusses spacing, rotations, percentages, matchups, or cause/effect. |
| `hot_take` | Bold opinion or confident judgment with little supporting evidence. | Uses exposed, best/worst, should, or a strong prediction without much proof. |
| `reaction` | Immediate emotional response, joke, meme, agreement, disagreement, or low-context remark. | Short replies, jokes, surprise, or game-thread-style responses. |

### Concrete Label Examples

- `analysis`: "Defenses do not respond to him shooting, so the weak-side help can stay in the lane." This gives a tactical cause-and-effect explanation.
- `analysis`: "If the bench never plays in close games, those players cannot become comfortable enough for the postseason." This makes a concrete developmental argument.
- `hot_take`: "Every analyst picked that flawed Lakers team, and they just got exposed." This is a strong judgment with little support.
- `hot_take`: "This team is never winning anything with that coach." This confidently predicts failure without evidence.
- `reaction`: "Gorilla Patrick Ewing, I'm sorry, what?" This is a surprise response rather than an argument.
- `reaction`: "The Cavs got smoked and the Celtics disintegrated from within." This is a brief event reaction with little explanation.

## Dataset

- Source: public `r/nba` comments collected from the PullPush Reddit archive API.
- File: `data/takemeter_rnba_labeled.csv`.
- Columns: `text`, `label`, `notes`, `source`, `reddit_id`, `created_utc`, `score`.
- Size: 210 examples.
- Split: 147 train, 31 validation, 32 test using stratified 70/15/15 splitting in `src/train.py`.

Label distribution:

| Label | Count |
| --- | ---: |
| `analysis` | 70 |
| `hot_take` | 70 |
| `reaction` | 70 |

Difficult labels:

- A short shooting-percentage comment was labeled `hot_take` because the numbers supported a quick claim but did not build much reasoning.
- A game-seven injury context comment was labeled `reaction` because it responded to the moment more than it argued from evidence.
- A rule-change idea about 3-point field goals was labeled `hot_take` because it asserted a proposal rather than only reacting.

## Fine-Tuning Approach

- Base model: `distilbert-base-uncased`.
- Training library: HuggingFace `Trainer` with PyTorch.
- Hyperparameters: 8 epochs, learning rate `2e-5`, batch size `16`, seed `42`.
- Model selection: checkpoints were compared using validation macro-F1, not test performance. Epoch 7 was selected with validation macro-F1 `0.8662`; the locked test set was then evaluated once for the final report.
- Decision: macro-F1 was used because all three labels matter and accuracy alone can hide collapse on one class.

## Baseline

The zero-shot baseline uses Groq `llama-3.3-70b-versatile` with the label definitions from `planning.md`. The prompt requires exactly one label name. It ran on the same locked 32-row test split as DistilBERT, and all 32 responses were parseable.

## Evaluation

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Groq zero-shot | 0.6250 | 0.5937 |
| Fine-tuned DistilBERT | 0.8438 | 0.8487 |

Fine-tuning improved accuracy by `21.88` percentage points over the zero-shot baseline.

### Groq Zero-Shot

| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `analysis` | 0.64 | 0.70 | 0.67 | 10 |
| `hot_take` | 0.75 | 0.27 | 0.40 | 11 |
| `reaction` | 0.59 | 0.91 | 0.71 | 11 |

### Fine-Tuned DistilBERT

| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `analysis` | 1.00 | 0.80 | 0.89 | 10 |
| `hot_take` | 0.71 | 0.91 | 0.80 | 11 |
| `reaction` | 0.90 | 0.82 | 0.86 | 11 |

Fine-tuned confusion matrix, rows are true labels and columns are predicted labels:

| True \ Predicted | analysis | hot_take | reaction |
| --- | ---: | ---: | ---: |
| `analysis` | 8 | 2 | 0 |
| `hot_take` | 0 | 10 | 1 |
| `reaction` | 0 | 2 | 9 |

Groq strongly favored `reaction` and recalled only 27% of the `hot_take` examples. Fine-tuning doubled `hot_take` F1 from `0.40` to `0.80` while improving every class. The fine-tuned model's remaining errors mostly move short, context-dependent `analysis` or `reaction` comments into `hot_take`.

## Wrong Predictions

| Text excerpt | True | Predicted | Analysis |
| --- | --- | --- | --- |
| "If you want to say his endurance is good for a 300 lb 7 footer..." | `analysis` | `hot_take` | The reply is argumentative and sarcastic. Its causal point is implicit, so the model follows the confrontational surface style. |
| "Are you gonna say the Celtics contract didn't work out..." | `hot_take` | `reaction` | The rhetorical-question format looks like a conversational reaction even though it advances a confident roster judgment. |
| "They just lost in game 7 to the favorite... two players playing injured." | `reaction` | `hot_take` | The comment supplies context, but the annotation treats it as an event response. This exposes genuine label ambiguity rather than a simple vocabulary failure. |
| "He might not have gone as hard in Game 4 if we were up 3-0." | `analysis` | `hot_take` | It contains a compact counterfactual explanation, but it is too short to show the longer reasoning pattern common in the training examples. |
| "Only if they sacrifice half their paycheck." | `reaction` | `hot_take` | The dry joke contains a strong implied opinion, so the model mistakes sarcasm for an unsupported assertion. |

## Sample Classifications

| Text excerpt | Predicted | Confidence | Note |
| --- | --- | ---: | --- |
| `The issue is you're not getting younger or healthier...` | `hot_take` | 58.1% | Correct: it is a confident roster judgment with limited evidence. |
| `"Gorilla" Patrick Ewing, I'm sorry, what?` | `reaction` | 43.7% | Correct: this is a surprise response rather than an argument. |
| `2016 and 2018 not quite back to back but yea` | `reaction` | 46.7% | Correct: it is a low-context correction/agreement. |
| `The "it means more for Liverpool" comment... Madrid is going to tear him apart.` | `analysis` | 53.9% | Correct: it gives a multi-step causal narrative with concrete details. |
| `The Cavs got smoked; the Celtics disintegrated from within.` | `reaction` | 46.8% | Correct: this is a short event summary and emotional reaction. |

## Reflection

I intended the model to distinguish evidence-backed reasoning, confident unsupported claims, and immediate reactions. Validation-based checkpoint selection helped it learn all three categories instead of collapsing one class: every class now has F1 of at least `0.80` on the test set.

The remaining gap is still structural. Compact causal claims and sarcastic reactions can look like hot takes because the intended distinction depends on missing context and communicative purpose, not just visible keywords. More paired examples about the same topic, plus a second human annotation pass on `hot_take` versus `reaction`, would make that boundary more reliable. The moderate confidence scores also suggest the interface should present predictions as guidance rather than definitive moderation decisions.

## Spec Reflection
The spec helped by forcing the label taxonomy and edge-case rules before model training. That made the final failure mode interpretable instead of just "the model is wrong." The implementation diverged from the Colab recommendation because I ran training locally in this repo; the same model, splits, metrics, and artifacts are still produced.

## AI Usage

- I used Codex to extract the assignment text from the provided `.docx`, scaffold the project, install dependencies, and implement the data/training/baseline/interface scripts.
- I used Codex to stress-test the labeling rules after inspecting sampled rows. The initial fallback overused `reaction`, so I revised the rule and rebuilt the dataset before final training.
- I used Codex to summarize wrong predictions into failure patterns, then kept the analysis grounded in the actual confusion matrix and examples.

## Demo Notes

A 3-5 minute demo should show the Streamlit app classifying 3-5 comments with label and confidence, then walk through `reports/evaluation_results.json`, `reports/confusion_matrix.png`, and the failure analysis above. Codex cannot record the video from here, but the app and artifacts are ready for recording.






