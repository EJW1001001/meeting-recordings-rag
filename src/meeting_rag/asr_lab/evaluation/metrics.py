"""Quality and speed metrics.
  WER  word error rate      = (substitutions + deletions + insertions) / words in the reference
  CER  character error rate = same at character level
  RTF  real-time factor     = processing seconds / audio seconds (0.25 → 1 h of audio in 15 min)
Accents, case and punctuation are ignored."""
import re
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^\w\s]", " ", text).split()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    return edit_distance(r, h) / max(len(r), 1)


def cer(ref, hyp):
    r, h = " ".join(normalize(ref)), " ".join(normalize(hyp))
    return edit_distance(r, h) / max(len(r), 1)


def rtf(processing_s, audio_s):
    return processing_s / audio_s if audio_s else None
