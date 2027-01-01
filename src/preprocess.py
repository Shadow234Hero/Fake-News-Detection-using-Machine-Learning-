import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()

# Matches common Reuters/wire datelines at the start of articles (e.g., "WASHINGTON (Reuters) - ")
DATELINE_PATTERN = re.compile(r"^.{0,80}?\b(?:Reuters|AP|AFP|UPI)\b\s*[-–—:]\s*", re.IGNORECASE)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.strip()
    # Strip source/dateline leakage before lowercasing
    text = DATELINE_PATTERN.sub("", text)
    text = text.lower()

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"<.*?>+", " ", text)                         # HTML tags
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)  # Punctuation
    text = re.sub(r"\b\w*\d\w*\b", " ", text)                   # Tokens containing digits

    tokens = [
        stemmer.stem(word)
        for word in text.split()
        if word not in stop_words and len(word) > 1
    ]
    return " ".join(tokens)