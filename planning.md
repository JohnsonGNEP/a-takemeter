# TakeMeter Planning

## Community

I chose `r/nba`, a large public NBA discussion community where comments range from quick game-thread reactions to detailed tactical arguments. It is a good fit for a classifier because the discourse is active, text-heavy, and visibly split between evidence-backed basketball reasoning, confident unsupported claims, and emotional or meme-like responses.

## Label Taxonomy

- `analysis`: The comment makes a structured basketball argument using evidence, causal reasoning, statistics, tactical detail, or concrete comparison.
  - Example: "On less than 3 shots a game, all wide open... defenses do not respond to him shooting. Thats what spacing is."
  - Example: "If you don't play 6-10 in tight situations, they are never going to get comfortable enough to play during the postseason."

- `hot_take`: The comment makes a bold or confident basketball opinion with little supporting evidence. It may contain a prediction, strong judgment, or team/player evaluation, but it asserts more than it proves.
  - Example: "Every single analyst picked that flawed lakers team to win. They just got exposed by Wolves."
  - Example: "Best answer I've ever heard to this question... there is proof we can't do it."

- `reaction`: The comment is mainly an immediate emotional response, joke, meme, agreement, disagreement, or low-context remark.
  - Example: "Adrian Peterson is an Oklahoma legend"
  - Example: "Ant vs Shai, this is for the tween tween enthusiasts"

These labels are mutually exclusive by primary communicative purpose: reasoning, assertion, or reaction.

## Hard Edge Cases

- Stat plus strong framing: If a comment uses a number but the number is only decorative and the comment does not reason from it, I label it `hot_take`. If the evidence would still support the point after removing the spicy framing, I label it `analysis`.
- Short causal claim: If a short comment explains why something happened, I label it `analysis` only when the reason is concrete. Otherwise it remains `hot_take`.
- Sarcastic one-liner: If sarcasm is mainly a joke or emotional response, I label it `reaction`, even if it implies an opinion.

Difficult annotation decisions found during labeling:

- "I mean he shot 39% this year from 3 and 38% the year before that. I'd say that's a good shooter" could be `analysis` because it has stats, but I labeled it `hot_take` because it is a quick claim with minimal reasoning.
- "They just lost in game 7 to the favorite to win. And had two players playing injured." could be `analysis`, but I labeled it `reaction` because it is mostly a contextual response to an event.
- "I love this. Make it an EX meter of sorts. 3pt fgs are a time-banked opportunity." could be `reaction`, but I labeled it `hot_take` because it proposes a rule interpretation rather than only reacting.

## Data Collection Plan

Data comes from public `r/nba` comments through the PullPush Reddit archive API. The collector saves raw comments in `data/raw_comments.json` and the labeled dataset in `data/takemeter_rnba_labeled.csv`. I targeted 70 examples per label for 210 total examples, giving every label at least 20% of the dataset and keeping the split balanced.

If one label became underrepresented, I would collect more comments from threads likely to contain that discourse type: post-game threads for `reaction`, transaction/player ranking threads for `hot_take`, and rules/tactics/salary threads for `analysis`.

## Evaluation Metrics

I will report accuracy, per-class precision/recall/F1, and a confusion matrix. Accuracy is useful because the dataset is balanced, but per-class F1 matters more because the main risk is the model collapsing two subjective labels into one. The confusion matrix shows which boundary is failing, especially `hot_take` versus `reaction` or `analysis`.

## Definition of Success

A useful first version would reach at least 70% overall accuracy and at least 0.60 F1 for every label. For a real community tool, I would also want calibrated confidence and manual review for low-confidence predictions. A classroom "good enough" result is lower if the error analysis clearly identifies what the model learned and what data would fix it.

## AI Tool Plan

- Label stress-testing: Use an AI assistant to generate boundary cases between `analysis` and `hot_take`, then revise decision rules before labeling. I tightened the stat-plus-framing rule after this step.
- Annotation assistance: I used a scripted first-pass labeler based on the taxonomy, then reviewed sample rows and revised the fallback rule so medium-length opinion comments did not default to `reaction`.
- Failure analysis: Use the model's wrong predictions to identify systematic confusion. The final report shows that `hot_take` is the hardest class and is often absorbed into `reaction`.

## Stretch Feature Plan

I implemented a simple Streamlit interface in `app/streamlit_app.py` that loads the fine-tuned model and displays a label plus confidence for new comments.
