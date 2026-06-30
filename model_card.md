# Model Card: Mood Machine

This model card covers **both** versions of the Mood Machine mood classifier:

1. A **rule based model** implemented in `mood_analyzer.py`
2. A **machine learning model** implemented in `ml_experiments.py` using scikit-learn

I built and compared both on the same labeled dataset in `dataset.py`.

## 1. Model Overview

**Model type:**
Both. The rule based model is the primary system; the ML model (bag-of-words +
logistic regression) is a comparison baseline trained on the same data.

**Intended purpose:**
Classify short, social-media-style text posts into one of four moods:
`positive`, `negative`, `neutral`, or `mixed`. This is a learning prototype,
not a production system.

**How it works (brief):**
- *Rule based:* the text is preprocessed into tokens, each known token adds or
  subtracts points from a running score, and the score (plus how much positive
  vs. negative signal appeared) is mapped to a label.
- *ML:* each post is turned into a bag-of-words count vector by `CountVectorizer`,
  and a `LogisticRegression` classifier learns which words predict which label
  from the labeled examples.

## 2. Data

**Dataset description:**
`SAMPLE_POSTS` contains 16 posts: the 6 starter posts plus 10 I added in Part 1.
Each post has exactly one matching label in `TRUE_LABELS` (an `assert` at the
bottom of `dataset.py` enforces equal length so the program can't silently
misalign).

**Labeling process:**
I labeled each post by my own reading of its dominant mood. For genuinely
contradictory posts (e.g. "stressed but proud") I used `mixed`. Several posts
are deliberately hard:
- `"I'm fine 🙂"` — labeled `neutral`, but the 🙂 reads as passive-aggressive to
  many people, so a reasonable person could call this `negative`.
- `"so happy i could cry 😭"` — labeled `positive`, but the crying emoji invites a
  `mixed`/`negative` reading.
- `"this is the worst best day ever lol"` — labeled `mixed`; it's an explicit
  contradiction.

**Important characteristics of your dataset:**
- Contains slang ("fire", "lowkey/highkey", "wicked", "lol")
- Contains emojis (🔥 💀 😭 🙂) and emoticons
- Includes a sarcastic post ("I absolutely love getting stuck in traffic…")
- Several posts express mixed feelings
- Posts are very short (a few words each)

**Possible issues with the dataset:**
- It is tiny (16 posts) — far too small to generalize.
- Labels are subjective; the edge cases above could be labeled differently.
- The classes are imbalanced (more positive than neutral/mixed).
- It is English-only and skews toward one slang register (US internet slang).

## 3. How the Rule Based Model Works

**Preprocessing (`preprocess`):**
- lowercases and strips whitespace
- pulls emoticons (`:)`, `:(`) out as whole tokens
- splits each emoji (non-ASCII char) into its own token so it can carry signal
- strips surrounding punctuation (`"day."` → `"day"`)
- collapses stretched words (`"soooo"` → `"soo"`)

**Scoring rules (`score_text` / `_score_details`):**
- Each starter positive word = **+1**, each negative word = **−1**.
- **Word weighting:** strong words are **±2** (`love`, `amazing`, `hate`,
  `terrible`, `worst`, `best`, `proud`).
- **Negation handling:** a negation word (`not`, `never`, `no`, `n't`…) flips the
  *next* sentiment word. `"not happy"` → −1, `"not bad"` → +1.
- **Emoji / slang signals:** 🔥 +1, 💀/😭 −1, 😡 −2, plus slang like `fire` +2,
  `trash` −2, `mid` −1.
- Neutral fillers (`fine`, `okay`, `meh`) are pinned to **0** so they never tip
  the score.

**Label mapping (`predict_label`):**
- If there is real signal on **both** sides (`pos_total ≥ 1` and `neg_total ≥ 1`)
  → `mixed`.
- Else `score > 0` → `positive`, `score < 0` → `negative`, `score == 0` → `neutral`.

**Strengths of this approach:**
- Fully transparent — `explain()` shows the exact score and which tokens caused it.
- Predictable and deterministic; easy to debug and patch.
- Handles clear cases, simple negation, and obvious slang/emoji well.

**Weaknesses of this approach:**
- A single strong keyword can dominate (this is why sarcasm fools it).
- It has no notion of context, tone, or world knowledge.
- It only knows words in its hand-written lists; unknown slang scores 0.
- Emoji are treated as fixed signals even when they invert the literal text.

## 4. How the ML Model Works

**Features used:** Bag of words via `CountVectorizer` (raw word counts; no emoji
or negation handling — the default tokenizer drops single-character emoji tokens).

**Training data:** The same `SAMPLE_POSTS` and `TRUE_LABELS` from `dataset.py`.

**Training behavior:** With only 16 examples the model essentially **memorizes**
the training set. Adding or relabeling posts noticeably shifts predictions on
similar sentences, because each word's learned weight comes from just a handful
of occurrences.

**Strengths and weaknesses:**
- *Strength:* learns word→label associations automatically, no hand-written lists.
- *Weakness:* with this little data it **overfits**. Its 1.00 score below is
  training accuracy (it is graded on the exact sentences it learned from), so it
  is not evidence of real ability. It also has no negation or emoji logic, so a
  word like "love" in a sarcastic post is only handled correctly because that
  specific sentence was in training.

## 5. Evaluation

**How I evaluated:**
- Rule based: `python main.py` prints each prediction vs. true label and an
  accuracy score over all 16 posts.
- ML: `python ml_experiments.py` trains then evaluates on the same 16 posts
  (training accuracy).

**Observed accuracy:**
- Rule based: **0.81** (13 / 16 correct)
- ML: **1.00** (16 / 16) — but this is training accuracy on the data it learned
  from, so it overstates real performance.

**Examples of correct predictions (rule based):**
- `"this movie was straight up fire 🔥🔥"` → `positive`. The slang "fire" (+2) and
  two 🔥 (+1 each) all point the same way.
- `"not bad at all honestly"` → `positive`. Negation correctly flips "bad" (−1)
  into +1.
- `"Lowkey stressed but highkey proud of myself rn"` → `mixed`. "stressed" (−1)
  and "proud" (+2) both fire, so both-sided signal → `mixed`.

**Examples of incorrect predictions (rule based):**
- `"I absolutely love getting stuck in traffic for two hours"` → predicted
  `positive`, true `negative`. **Sarcasm.** "love" (+2) dominates; the model has
  no way to know the sentence is ironic.
- `"I'm fine 🙂"` → predicted `positive`, true `neutral`. The 🙂 is scored +1, but
  here it's passive-aggressive — the literal-vs-intended gap defeats a fixed
  emoji weight.
- `"so happy i could cry 😭"` → predicted `mixed`, true `positive`. "happy" (+1)
  and 😭 (−1) cancel, triggering the both-sided `mixed` rule, even though the post
  is clearly happy.

**How the failures differ between models:**
The ML model "got these right" only because it had memorized them. On *new*
sarcastic or emoji-conflicting text it would have no advantage — and unlike the
rule model, it can't explain its reasoning. The rule model fails visibly and
explainably; the ML model fails invisibly and would generalize poorly.

## 6. Limitations

- The dataset is tiny (16 posts), so neither model generalizes.
- Neither model detects **sarcasm or irony** — the most reliable failure.
- The rule model is brittle: one strong keyword can decide the whole label.
- Emoji are treated as fixed signals even when their meaning is contextual
  (🙂 passive-aggressive, 😭 tears of joy).
- The ML model's headline accuracy is **training accuracy**, not held-out
  accuracy, so it is misleading.
- Both are English-only and tuned to one slang register.

## 7. Ethical Considerations

- **Missing distress:** a passive-aggressive or sarcastic message masking real
  distress (like `"I'm fine 🙂"`) could be misread as `positive`/`neutral`. In a
  mental-health or moderation context that is a harmful miss.
- **Dialect / cultural bias:** the vocabulary encodes one group's slang. Posts
  in other dialects, languages, or age groups would be scored 0 (rule model) or
  mislabeled (ML model), so the system works best for people who write like its
  authors and worse for everyone else.
- **Privacy:** mood detection over personal messages is sensitive; analyzing
  someone's posts to infer emotional state has real privacy implications and
  should be opt-in and transparent.
- **Overconfidence:** the ML model's 1.00 could be quoted out of context to
  suggest the system is reliable. It is not.

## 8. Ideas for Improvement

- Add far more labeled data, and evaluate on a **held-out test set** (not training
  accuracy) — or use cross-validation.
- Use TF-IDF instead of raw counts, and configure the vectorizer to keep emoji.
- Give the ML model the rule model's preprocessing (negation markers, emoji
  tokens) as extra features.
- Expand the rule model's lexicon and add multi-word slang ("no cap", "straight
  up").
- For sarcasm/context, move to a small pretrained transformer model.
- Collect labels from multiple annotators and measure agreement on the edge cases.
