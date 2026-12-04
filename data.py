
"""Load and prepare text documents from the 20 Newsgroups dataset."""

from sklearn.datasets import fetch_20newsgroups


# Configuration
N_DOCS = 6000
RANDOM_SEED = 42
MIN_CHARS = 200


def load_documents(n_docs=N_DOCS, min_chars=MIN_CHARS):
    """Load and return a filtered list of documents.

    Fetches all 20 Newsgroups messages, removes headers, footers, and
    quoted text, filters out short messages, and returns up to n_docs.

    Args:
        n_docs: Maximum number of documents to return.
        min_chars: Minimum number of characters required in a document.

    Returns:
        A list of dictionaries. Each dictionary contains the document
        text and its newsgroup category.
    """
    ds = fetch_20newsgroups(
        subset="all",
        shuffle=True,
        random_state=RANDOM_SEED,
        remove=("headers", "footers", "quotes"),
    )

    docs = []

    for text, label in zip(ds.data, ds.target):
        # Remove leading and trailing whitespace.
        text = text.strip()

        # Skip documents that are shorter than the minimum length.
        if len(text) >= min_chars:
            docs.append({
                "text": text,
                "category": ds.target_names[label],
            })

    # Return only the requested number of documents.
    return docs[:n_docs]


if __name__ == "__main__":
    # Load the documents and display a sample.
    docs = load_documents()

    print(len(docs), "documents")
    print(docs[0]["category"], "|", docs[0]["text"][:200])
