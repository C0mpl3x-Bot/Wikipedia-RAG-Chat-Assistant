import re
import string
import nltk
import nltk.stem
from nltk.corpus import stopwords as nltk_stopwords, words as nltk_words

# Match your original behaviour but make downloads safer
nltk.download("stopwords", quiet=True)
nltk.download("words", quiet=True)

# Your original app used punkt_tab; many installs only have punkt.
# Try punkt_tab first, fall back to punkt.
try:
    nltk.download("punkt_tab", quiet=True)
except Exception:
    nltk.download("punkt", quiet=True)

url_pattern = re.compile(r"(http://\S+|https://\S+|www\.\S+)")
contraction_pattern = re.compile(r"'s|'m|'t|'re|'ve|'ll|'d")

stopwords = set(nltk_stopwords.words("english"))
punctuations = set(string.punctuation)
english_vocab = set(word.lower() for word in nltk_words.words())
stemmer = nltk.stem.PorterStemmer()

def tokenize(text: str):
    text = text.strip()
    text = " ".join(text.split())
    text = url_pattern.sub("", text)
    text = contraction_pattern.sub("", text)
    text = text.replace("’", "").replace("'", "")

    tokens = nltk.word_tokenize(text)

    processed_tokens = []
    for token in tokens:
        token = stemmer.stem(token.lower())
        if token.isalpha() and token not in stopwords and token not in punctuations and token in english_vocab:
            processed_tokens.append(token)
    return processed_tokens
