import json
import os
import urllib.parse
import urllib.request

TITLES = [
    "Machine learning",
    "Neural network (machine learning)",
    "Backpropagation",
    "Gradient descent",
    "Overfitting",
    "Convolutional neural network",
    "Large language model",
    "Retrieval-augmented generation",
]
API = "https://en.wikipedia.org/w/api.php"
MAX_CHARS = 20000  # keep each article small so indexing stays quick and cheap


def fetch(title: str) -> str:
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": title,
        "format": "json",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "RAGScope-learning-project/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    page = next(iter(data["query"]["pages"].values()))
    return page.get("extract", "")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for title in TITLES:
        text = fetch(title)[:MAX_CHARS]
        if not text:
            print("skipped (not found):", title)
            continue
        name = "".join(c if c.isalnum() else "_" for c in title.lower()) + ".txt"
        with open(os.path.join("data", name), "w", encoding="utf-8") as f:
            f.write(text)
        print("saved", name, len(text), "characters")