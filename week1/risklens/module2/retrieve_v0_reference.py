baseline_index, baseline_vectors = build_index([d["text"] for d in corpus])

def retrieve_v0(query, k=4):
    """Deliberately naive unprefixed dense retrieval; safe top-k bounds."""
    if type(k) is not int or k < 1: raise ValueError("k must be a positive integer")
    if not corpus: raise ValueError("Build the frozen corpus first")
    query_vector = np.ascontiguousarray(embedder.encode([query], normalize_embeddings=True), dtype=np.float32)
    scores, indices = baseline_index.search(query_vector, min(k, len(corpus)))
    return [{**corpus[int(i)], "score": float(score)} for score, i in zip(scores[0], indices[0]) if i >= 0]
