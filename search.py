import re
import math
import heapq
import time
from nltk.stem.porter import PorterStemmer
from pathlib import Path
import bisect
import sys

INDEX_DIR = Path("index_out")

TOKEN_RE = re.compile(r"[a-z0-9]+")

#weighting for important html words (tunable)
IMP_BOOST = 1.5

# rather than storing all offsets, just store every 128th and use binary search to search for terms
OFFSET_BLOCK = 128
sparse_terms = []
sparse_pos = []
offsets_file = None
offsets_size = 0
n_tokens = 0

#offsets = {}
doc_urls = {}
index_file = None
n_docs = 0
stemmer = PorterStemmer()

def load_index(index_dir=INDEX_DIR):
    """ open all stored files """

    global index_file, n_docs, offsets_file, offsets_size, n_tokens
    index_dir = Path(index_dir)

    path = index_dir / "offsets.tsv"
    pos = 0

    with open(path, "rb") as f:
        for i, line in enumerate(f):
            if i % OFFSET_BLOCK == 0:
                sparse_terms.append(line.split(b"\t", 1)[0].decode("utf-8"))
                sparse_pos.append(pos)
            pos += len(line)
            n_tokens = i + 1
    offsets_size = pos
    offsets_file = open(path, "rb")

    with open(index_dir / "doc_map.tsv", encoding="utf-8") as f:
        for line in f:
            doc_id, _, url = line.rstrip("\n").partition("\t")
            if url:
                doc_urls[doc_id] = url

    n_docs = len(doc_urls)
    index_file = open(index_dir / "index.txt", "rb")

def tokenize(text):
    """ tokenize and stem input """

    return [stemmer.stem(t) for t in TOKEN_RE.findall(text.lower())]

def query_terms(query):
    """ process query terms """

    return list(dict.fromkeys(tokenize(query)))

def find_offset(term):
    """ find position of term's line in index.txt or None if it isn't indexed """

    # find which block in offsets.tsv has the term from the sparse terms list
    i = bisect.bisect_right(sparse_terms, term) - 1
    if i < 0:
        return None

    start = sparse_pos[i]
    end = sparse_pos[i+1] if i + 1 < len(sparse_pos) else offsets_size

    offsets_file.seek(start)
    block = offsets_file.read(end-start)

    target = term.encode("utf-8")
    for line in block.split(b"\n"):
        if not line:
            continue
        t, off = line.split(b"\t")
        if t == target:
            return int(off)
        #lines sorted so this term isn't here
        if t > target:
            break
    return None

def get_postings(term):
    """ parses all postings of a term """

    off = find_offset(term)
    if off is None:
        return None
    index_file.seek(off)
    line = index_file.readline().decode("utf-8", errors="replace")
    tok, _, rest = line.rstrip("\n").partition("\t")
    if tok != term:
        raise ValueError(f"Offset mismatch for {term!r}: got {tok!r}")

    postings = {}
    for entry in rest.split(","):
        d, tf, imp = entry.split(":")
        postings[d] = (int(tf), int(imp))
    return postings

def term_weight(tf, imp):
    """ calculates new weighted score for important html words """
    
    return (1 + math.log10(tf)) + IMP_BOOST * math.log10(1 + imp)

# term: {doc_id: tf}
def load_term_postings(terms):
    """ parse through all terms """

    plist = {}
    for t in terms:
        postings = get_postings(t)
        if not postings:
            return None
        plist[t] = postings

    return plist

def intersect_postings(plist):
    """ finds intersections and returns them, otherwise none """

    #sort so that rarer terms are at the front (list of terms)
    ordered = sorted(plist, key=lambda t: len(plist[t]))
    candidates = set(plist[ordered[0]])
    for t in ordered[1:]:
        #bitwise and to match all the overlap between the term(s)
        candidates &= plist[t].keys()
        if not candidates:
            break
    return candidates

def compute_idf(plist):
    """ postings that spam a certain term are reduced by log base 10 (idf score) """

    return {t: math.log10(n_docs / len(p)) for t, p in plist.items()}

def doc_vector(doc_id, terms, plist, idf):
    """ get frequency term weights (tf-idf scoring) """

    return [term_weight(*plist[t][doc_id]) * idf[t] for t in terms]

def top_by_tfidf(candidates, terms, plist, idf):
    """ only take best candidates for better efficiency """

    scored = ((sum(doc_vector(d, terms, plist, idf)), d) for d in candidates)
    return heapq.nlargest(500, scored)

def norm(vector):
    """ magnitude of a vector for cosine similarity """

    return math.sqrt(sum(x*x for x in vector)) or 1e-9 #avoids division by 0

def cosine_similarity(a,b):
    """ compute cosine similarity score (A*B) / (||A|| ||B||) """

    return sum(x*y for x, y in zip(a,b)) / (norm(a) * norm(b))

def rank_candidates(top, terms, plist, idf):

    query_vector = [idf[t] for t in terms]
    best_sum = top[0][0] or 1e-9 #avoids division by 0
    ranked = []

    for tfidf_sum, d in top:
        cosine = cosine_similarity(query_vector, doc_vector(d, terms, plist, idf))
        ranked.append((0.3*cosine + 0.7*tfidf_sum / best_sum, d)) #values need tuning later

    ranked.sort(reverse=True)

    return ranked

def pick_unique_urls(ranked, k):
    """ returns k best results """

    return [(score, doc_urls[d]) for score, d in ranked[:k]]

def search(query, k=5):
    """ AND query handling along with normal search """

    terms = query_terms(query)
    if not terms:
        return [], 0

    plist = load_term_postings(terms)
    if plist is None:
        return [], 0

    candidates = intersect_postings(plist)
    if not candidates:
        return [], 0

    idf = compute_idf(plist)
    top = top_by_tfidf(candidates, terms, plist, idf)
    ranked = rank_candidates(top, terms, plist, idf)

    return pick_unique_urls(ranked, k), len(candidates)

def format_results(query):
    t0 = time.perf_counter()
    results, total = search(query)
    ms = (time.perf_counter() - t0) * 1000
    lines = [f"Query: {query}  ({total} matches, {ms:.2f} ms)"]
    if not results:
        lines.append("  no results")
    lines += [f"  {i}. {url}" for i, (_, url) in enumerate(results, 1)]
    return "\n".join(lines)

def main():
    index_dir = sys.argv[1] if len(sys.argv) > 1 else INDEX_DIR

    print("Loading index...")
    load_index(index_dir)
    print(f"Ready: {n_docs} documents, {n_tokens} tokens")

    while True:
        try:
            q = input("\nEnter a query: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in ("", "quit", "exit"):
            break
        print(format_results(q))

if __name__ == "__main__":
    main()