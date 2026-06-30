# mood_analyzer.py
"""
Rule based mood analyzer for short text snippets.

This class starts with very simple logic:
  - Preprocess the text
  - Look for positive and negative words
  - Compute a numeric score
  - Convert that score into a mood label
"""

import re
import string
from typing import List, Dict, Tuple, Optional

from dataset import POSITIVE_WORDS, NEGATIVE_WORDS


# Words that flip the sentiment of the NEXT sentiment word they precede.
# "not happy" -> negative, "not bad" -> positive.
NEGATION_WORDS = {
    "not", "no", "never", "without", "hardly", "barely",
    "dont", "don't", "cant", "can't", "isnt", "isn't",
    "wasnt", "wasn't", "aint", "ain't",
}

# Emoticons we want to keep as whole tokens instead of stripping as punctuation.
EMOTICONS = {":)", ":-)", ":(", ":-(", ":'(", ";)", ":d", ":p", ":/"}

# Extra signal words beyond the starter lists: slang and a few sentiment
# words the dataset needs. Positive numbers = positive mood, negative = negative.
# Stronger feelings get a magnitude of 2.
EXTRA_WEIGHTS: Dict[str, int] = {
    # stronger versions of starter words
    "love": 2, "amazing": 2, "awesome": 2, "wonderful": 2,
    "hate": -2, "terrible": -2, "awful": -2,
    # extra plain-English sentiment the dataset uses
    "proud": 2, "hopeful": 1, "best": 2, "worst": -2, "special": 0,
    # internet slang
    "fire": 2, "lit": 1, "goated": 2, "wicked": 1, "lol": 1,
    "trash": -2, "mid": -1,
    # neutral fillers (explicitly 0 so they never tip the score)
    "fine": 0, "okay": 0, "ok": 0, "meh": 0,
    # emoji + emoticons
    "🔥": 1, "🙂": 1, "😂": 1, "😍": 2, "🥳": 2, "👍": 1, "❤": 2,
    "💀": -1, "😭": -1, "😢": -1, "😡": -2, "👎": -1,
    ":)": 1, ":-)": 1, ";)": 1, ":d": 1, ":(": -1, ":-(": -1, ":'(": -1,
}


class MoodAnalyzer:
    """
    A very simple, rule based mood classifier.
    """

    def __init__(
        self,
        positive_words: Optional[List[str]] = None,
        negative_words: Optional[List[str]] = None,
    ) -> None:
        # Use the default lists from dataset.py if none are provided.
        positive_words = positive_words if positive_words is not None else POSITIVE_WORDS
        negative_words = negative_words if negative_words is not None else NEGATIVE_WORDS

        # Store as sets for faster lookup / explanations.
        self.positive_words = set(w.lower() for w in positive_words)
        self.negative_words = set(w.lower() for w in negative_words)

        # Build a single token -> weight table. Starter words default to +/-1,
        # then EXTRA_WEIGHTS overrides/extends them (stronger words, slang, emoji).
        self.weights: Dict[str, int] = {}
        for w in self.positive_words:
            self.weights[w] = 1
        for w in self.negative_words:
            self.weights[w] = -1
        self.weights.update(EXTRA_WEIGHTS)

    # ---------------------------------------------------------------------
    # Preprocessing
    # ---------------------------------------------------------------------

    def preprocess(self, text: str) -> List[str]:
        """
        Convert raw text into a list of tokens the model can work with.

        TODO: Improve this method.

        Right now, it does the minimum:
          - Strips leading and trailing whitespace
          - Converts everything to lowercase
          - Splits on spaces

        Ideas to improve:
          - Remove punctuation
          - Handle simple emojis separately (":)", ":-(", "🥲", "😂")
          - Normalize repeated characters ("soooo" -> "soo")
        """
        text = text.strip().lower()

        # 1. Pad emoticons (":)", ":(") so they survive as their own tokens
        #    instead of being shredded by punctuation stripping later.
        for emo in EMOTICONS:
            if emo in text:
                text = text.replace(emo, f" {emo} ")

        # 2. Pad each non-ASCII character (emoji like 🔥 💀 😭) so it becomes
        #    its own token. Emoji carry strong mood signals on their own.
        spaced = []
        for ch in text:
            if ord(ch) > 127:
                spaced.append(f" {ch} ")
            else:
                spaced.append(ch)
        text = "".join(spaced)

        tokens: List[str] = []
        for raw in text.split():
            # Keep emoticons / single emoji exactly as-is.
            if raw in EMOTICONS or (len(raw) == 1 and ord(raw[0]) > 127):
                tokens.append(raw)
                continue

            # 3. Strip surrounding punctuation ("day." -> "day", "love!!" -> "love").
            word = raw.strip(string.punctuation)
            if not word:
                continue

            # 4. Normalize stretched words ("soooo" -> "soo", "yayyyy" -> "yay").
            word = re.sub(r"(.)\1{2,}", r"\1\1", word)
            tokens.append(word)

        return tokens

    # ---------------------------------------------------------------------
    # Scoring logic
    # ---------------------------------------------------------------------

    def score_text(self, text: str) -> int:
        """
        Compute a numeric "mood score" for the given text.

        Positive words increase the score.
        Negative words decrease the score.

        TODO: You must choose AT LEAST ONE modeling improvement to implement.
        For example:
          - Handle simple negation such as "not happy" or "not bad"
          - Count how many times each word appears instead of just presence
          - Give some words higher weights than others (for example "hate" < "annoyed")
          - Treat emojis or slang (":)", "lol", "💀") as strong signals
        """
        return self._score_details(text)["score"]

    def _score_details(self, text: str) -> Dict[str, object]:
        """
        Shared scoring engine used by score_text(), predict_label(), and
        explain(). Returns the total score plus a breakdown of which tokens
        pushed positive vs negative, so callers don't have to re-scan.

        Enhancements implemented here:
          - Word weighting: strong words (love, hate, terrible) count as +/-2.
          - Negation handling: a negation word flips the next sentiment word,
            so "not happy" scores negative and "not bad" scores positive.
          - Emoji / slang signals: 🔥 💀 😭 and slang like "fire"/"trash"
            carry weight via the self.weights table.
        """
        tokens = self.preprocess(text)

        score = 0
        pos_total = 0          # sum of positive contributions (after negation)
        neg_total = 0          # absolute sum of negative contributions
        pos_hits: List[str] = []
        neg_hits: List[str] = []
        negate = False         # is the next sentiment word negated?

        for token in tokens:
            if token in NEGATION_WORDS:
                negate = True
                continue

            weight = self.weights.get(token, 0)
            if weight == 0:
                # Unknown / neutral word: doesn't consume the negation flag,
                # so "not really happy" still flips "happy".
                continue

            if negate:
                weight = -weight
                negate = False

            score += weight
            if weight > 0:
                pos_total += weight
                pos_hits.append(token)
            else:
                neg_total += -weight
                neg_hits.append(token)

        return {
            "score": score,
            "pos_total": pos_total,
            "neg_total": neg_total,
            "pos_hits": pos_hits,
            "neg_hits": neg_hits,
        }

    # ---------------------------------------------------------------------
    # Label prediction
    # ---------------------------------------------------------------------

    def predict_label(self, text: str) -> str:
        """
        Turn the numeric score for a piece of text into a mood label.

        The default mapping is:
          - score > 0  -> "positive"
          - score < 0  -> "negative"
          - score == 0 -> "neutral"

        TODO: You can adjust this mapping if it makes sense for your model.
        For example:
          - Use different thresholds (for example score >= 2 to be "positive")
          - Add a "mixed" label for scores close to zero
        Just remember that whatever labels you return should match the labels
        you use in TRUE_LABELS in dataset.py if you care about accuracy.
        """
        details = self._score_details(text)
        score = details["score"]
        pos_total = details["pos_total"]
        neg_total = details["neg_total"]

        # "mixed": the text carries real signal on BOTH sides at once,
        # e.g. "stressed but proud" or "the worst best day ever".
        if pos_total >= 1 and neg_total >= 1:
            return "mixed"

        if score > 0:
            return "positive"
        if score < 0:
            return "negative"
        return "neutral"

    # ---------------------------------------------------------------------
    # Explanations (optional but recommended)
    # ---------------------------------------------------------------------

    def explain(self, text: str) -> str:
        """
        Return a short string explaining WHY the model chose its label.

        TODO:
          - Look at the tokens and identify which ones counted as positive
            and which ones counted as negative.
          - Show the final score.
          - Return a short human readable explanation.

        Example explanation (your exact wording can be different):
          'Score = 2 (positive words: ["love", "great"]; negative words: [])'

        The current implementation is a placeholder so the code runs even
        before you implement it.
        """
        details = self._score_details(text)
        return (
            f"Score = {details['score']} "
            f"(positive: {details['pos_hits'] or '[]'}, "
            f"negative: {details['neg_hits'] or '[]'})"
        )
