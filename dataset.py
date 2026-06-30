"""
Shared data for the Mood Machine lab.

This file defines:
  - POSITIVE_WORDS: starter list of positive words
  - NEGATIVE_WORDS: starter list of negative words
  - SAMPLE_POSTS: short example posts for evaluation and training
  - TRUE_LABELS: human labels for each post in SAMPLE_POSTS
"""

# ---------------------------------------------------------------------
# Starter word lists
# ---------------------------------------------------------------------

POSITIVE_WORDS = [
    "happy",
    "great",
    "good",
    "love",
    "excited",
    "awesome",
    "fun",
    "chill",
    "relaxed",
    "amazing",
]

NEGATIVE_WORDS = [
    "sad",
    "bad",
    "terrible",
    "awful",
    "angry",
    "upset",
    "tired",
    "stressed",
    "hate",
    "boring",
]

# ---------------------------------------------------------------------
# Starter labeled dataset
# ---------------------------------------------------------------------

# Short example posts written as if they were social media updates or messages.
SAMPLE_POSTS = [
    "I love this class so much",
    "Today was a terrible day",
    "Feeling tired but kind of hopeful",
    "This is fine",
    "So excited for the weekend",
    "I am not happy about this",
]

# Human labels for each post above.
# Allowed labels in the starter:
#   - "positive"
#   - "negative"
#   - "neutral"
#   - "mixed"
TRUE_LABELS = [
    "positive",  # "I love this class so much"
    "negative",  # "Today was a terrible day"
    "mixed",     # "Feeling tired but kind of hopeful"
    "neutral",   # "This is fine"
    "positive",  # "So excited for the weekend"
    "negative",  # "I am not happy about this"
]

# ---------------------------------------------------------------------
# Expanded dataset (Part 1)
# ---------------------------------------------------------------------
#
# These extra posts mix slang, emojis, sarcasm, and genuinely mixed
# feelings. A few are deliberately hard to label, and some are designed
# to trip up the rule based model (see notes). Each .append() pairs one
# post with one label so the two lists stay the same length.

SAMPLE_POSTS.append("Lowkey stressed but highkey proud of myself rn")
TRUE_LABELS.append("mixed")          # tension between stressed + proud

SAMPLE_POSTS.append("this movie was straight up fire 🔥🔥")
TRUE_LABELS.append("positive")       # "fire" = slang for great

SAMPLE_POSTS.append("I absolutely love getting stuck in traffic for two hours")
TRUE_LABELS.append("negative")       # SARCASM — "love" makes the rule model fail

SAMPLE_POSTS.append("ugh mondays 💀")
TRUE_LABELS.append("negative")       # 💀 used to mean "I'm dead / done"

SAMPLE_POSTS.append("not bad at all honestly")
TRUE_LABELS.append("positive")       # negation: "not bad" -> good

SAMPLE_POSTS.append("I'm fine 🙂")
TRUE_LABELS.append("neutral")        # EDGE CASE: 🙂 reads as passive-aggressive
                                     # to some people -> reasonable disagreement

SAMPLE_POSTS.append("honestly today was just okay nothing special")
TRUE_LABELS.append("neutral")        # flat / low-energy, no strong signal

SAMPLE_POSTS.append("so happy i could cry 😭")
TRUE_LABELS.append("positive")       # EDGE CASE: positive words + a "crying"
                                     # emoji -> easy to misread as mixed/negative

SAMPLE_POSTS.append("this is the worst best day ever lol")
TRUE_LABELS.append("mixed")          # explicit contradiction

SAMPLE_POSTS.append("wicked excited for the concert tonight")
TRUE_LABELS.append("positive")       # "wicked" = slang intensifier, not negative

# Sanity check: the two lists must stay aligned or main.py / ml_experiments.py
# will produce misaligned or crashing results.
assert len(SAMPLE_POSTS) == len(TRUE_LABELS), (
    f"SAMPLE_POSTS ({len(SAMPLE_POSTS)}) and TRUE_LABELS "
    f"({len(TRUE_LABELS)}) must be the same length."
)
