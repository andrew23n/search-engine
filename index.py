from nltk.stem.porter import PorterStemmer
from bs4 import BeautifulSoup
from urllib.parse import urldefrag
from itertools import groupby
import os
import json
import re
import heapq
import shutil
import lxml
import sys

DEV_PATH = "/Users/andrewnguyen/Desktop/uciclasses/2026-2027/cs121/assignment3/m1/DEV"
OUT_DIR = "index_out"

IMPORTANT_TAGS = {"title":3, "h1":3, "h2":2, "h3":2, "b":1, "strong":1}
TOKEN_RE = re.compile(r"[a-z0-9]+")
BATCH_SIZE = 5000

doc_id = []
stemmer = PorterStemmer()
inverted_index = {}
partial_files = []
seen_urls = set()

def tokenize(document: str) -> dict:
    """ tokenize and stemming """

    tokens = TOKEN_RE.findall(document.lower())
    stemmed_tokens = [stemmer.stem(token) for token in tokens]
    tf = {}
    for word in stemmed_tokens:
        if word in tf:
            tf[word] += 1
        else:
            tf[word] = 1

    return tf

def parse_json(path: str) -> str:
    """ parse through the json files """
    try:
        with open(path, 'r') as read_file:
            file = json.load(read_file)
    except:
        return None

    soup = BeautifulSoup(file["content"], "lxml")
    for tag in soup.find_all(['script', 'style']):
        tag.decompose()

    url = urldefrag(file["url"])[0]
    body = soup.get_text(" ")
    important = [(IMPORTANT_TAGS[t.name], t.get_text(" ")) for t in soup.find_all(list(IMPORTANT_TAGS))]

    return url, body, important

def build_postings(body: str, weighted: dict) -> dict:
    """ returns {term: [tf, imp]} for one document """
 
    postings = {term: [tf, 0] for term, tf in tokenize(body).items()}
    for weight, text in weighted:
        for term, count in tokenize(text).items():
            if term in postings:
                postings[term][1] += weight * count
    return postings

def add_to_inverted_index(tf: dict, id: int) -> None:
    """ adds tokens of document to inverted index """

    for word in tf:
        if word in inverted_index:
            inverted_index[word][id] = tf[word]
        else:
            inverted_index[word] = {id: tf[word]}

def write_partial_index() -> None:
    """ writes in-memory index to disk then resets the inverted index"""
    if not inverted_index:
        return

    path = os.path.join(OUT_DIR, "partials", f"partial_{len(partial_files)+1:04d}.txt")
    with open(path, "w") as f:
        for word in sorted(inverted_index):
            postings = ",".join(f"{d}:{c[0]}:{c[1]}" for d, c in inverted_index[word].items())
            f.write(f"{word}\t{postings}\n")

    partial_files.append(path)
    inverted_index.clear()

def read_partial_index(path: str):
    """ yields partial index stored in disk one line at a time """

    with open(path, "r") as f:
        for line in f:
            word, postings = line.rstrip("\n").split("\t", 1)
            yield word, postings

def merge_partial_index() -> int:
    """ merges partial indexes into one index.txt file """

    streams = [read_partial_index(path) for path in partial_files]
    merged = heapq.merge(*streams, key=lambda pair: pair[0])

    unique_terms = 0
    # byte position of current line in index.txt so it is easier to find line later
    # this is because each line may be a different length due to popular words being included in more docs
    offset = 0

    with open(os.path.join(OUT_DIR, "index.txt"), "wb") as index_file, open(os.path.join(OUT_DIR, "offsets.tsv"), "w", encoding="utf-8") as offsets_file:
        for word, group in groupby(merged, key=lambda pair: pair[0]):
            all_postings = ",".join(postings for _, postings in group)
            line = f"{word}\t{all_postings}\n".encode("utf-8")

            offsets_file.write(f"{word}\t{offset}\n")
            index_file.write(line)

            offset += len(line)
            unique_terms += 1

    return unique_terms

def process_directory(domain: str) -> None:
    """ processes a single subfolder of DEV """

    folder = os.path.join(DEV_PATH, domain)

    for site in os.listdir(folder):
        if not site.endswith(".json"):
            continue

        parsed = parse_json(os.path.join(folder, site))
        if parsed is None:
            continue

        url, body, weighted = parsed
        if url in seen_urls:
            continue

        postings = build_postings(body, weighted)
        if not postings:
            continue

        seen_urls.add(url)
        curr_id = len(doc_id)
        doc_id.append({'id': curr_id, 'url': url})
        add_to_inverted_index(postings, curr_id)

        if len(doc_id) % BATCH_SIZE == 0:
            print(f"Indexed {len(doc_id)} documents", flush=True)
            write_partial_index()

def match_doc_to_url() -> None:
    """ extra file which maps the documents to the urls """

    with open(os.path.join(OUT_DIR, "doc_map.tsv"), "w") as f:
        for doc in doc_id:
            f.write(f"{doc['id']}\t{doc['url']}\n")

def write_report(unique_terms) -> None:
    """ creates report with appropriate statistics """

    index_kb = os.path.getsize(os.path.join(OUT_DIR, "index.txt")) / 1024
    report = (
        f"Number of indexed documents: {len(doc_id)}\n"
        f"Number of unique tokens: {unique_terms}\n"
        f"Total size of index on disk (KB): {index_kb:.2f}\n"
    )
    with open(os.path.join(OUT_DIR, "report.txt"), "w") as f:
        f.write(report)

def process_dev():
    """ process the entire DEV folder """

    partial_dir = os.path.join(OUT_DIR, "partials")
    shutil.rmtree(partial_dir, ignore_errors=True)
    os.makedirs(partial_dir, exist_ok=True)

    for folder in os.listdir(DEV_PATH):
        if os.path.isdir(os.path.join(DEV_PATH, folder)):
            process_directory(folder)

    # whatever is left in memory if it hasn't reach 5000 documents
    write_partial_index()

    unique_terms = merge_partial_index()
    print(f"Merging {len(partial_files)} partial indexes...")
    shutil.rmtree(partial_dir, ignore_errors=True)

    print("Writing reports and extra files...")
    match_doc_to_url()
    write_report(unique_terms)

    print("Finished")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("A path to the DEV folder is required")

    DEV_PATH = sys.argv[1]
    if len(sys.argv) > 2:
        OUT_DIR = sys.argv[2]
    os.makedirs(OUT_DIR, exist_ok=True)
    
    process_dev()