Files
-----
  index.py    The indexer. Reads the DEV folder and builds the index on disk.
  search.py   The search component. Console prompt: type a query, get ranked URLs.
 
Requirements
------------------------
  Python 3.8 or newer and these packages:
 
      pip install nltk beautifulsoup4 lxml
      (or pip3)
 
1. Building the index
------------------------------
  python3 index.py <path to the DEV folder> [output directory]
 
  Example:
 
      python3 index.py /path/to/DEV
 
  - <path to the DEV folder> is the folder that contains one subfolder per
    domain, each holding the .json pages.
  - [output directory] is optional and defaults to "index_out", created in the
    directory you run the command from.
  - Progress is printed every 5000 documents. When it finishes, index_out
    contains:
        index.txt     the inverted index (one line per term)
        offsets.tsv   term -> byte position of that term's line in index.txt
        doc_map.tsv   document id -> url
        report.txt    number of documents, number of unique tokens,
                      size of the index on disk (KB)
 
2. Start the search interface
-----------------------------
  Run it from the same directory that contains the index_out folder:
 
      python3 search.py [path to index directory]      (default: index_out)
 
  Wait for the line "Ready: <N> documents, <M> tokens".
 
3. Run a query
--------------------------
  At the prompt, type the words and press Enter:
 
      Enter a query: machine learning
 
  The program prints the number of matching pages, the query time in
  milliseconds and the top 5 URLs, best first. Press Enter on an empty line
  (or type "quit" or "exit") to stop.


Specifications of each file
------------------------
Indexing (index.py)
  - Tokens are alphanumeric sequences, lowercased, and stemmed with the Porter
    stemmer (nltk). No stop words are removed.
  - Text inside title, h1, h2, h3, b and strong tags is treated as important,
    with weights 3, 3, 2, 2, 1 and 1.
  - A posting is doc_id:tf:imp, where tf is the number of times the term
    appears in the page and imp is the weighted count of its appearances inside
    important tags.
  - Pages are identified by URL with the #fragment removed; a URL seen before
    is skipped.
  - The in-memory index is written to disk as a sorted partial index every 5000
    documents, then all partial indexes are merged into index.txt (k-way merge
    with heapq.merge). offsets.tsv records where each term's line starts in
    index.txt.
 
Searching (search.py)
  - The query is tokenized and stemmed the same way as the documents. Only pages
    that contain ALL query terms are returned (AND query).
  - The full index is never loaded into memory. Only a sparse index is kept: every
    128th term of offsets.tsv with the byte position of its line. To find a term,
    the program binary-searches that small list, reads the one block of
    offsets.tsv it points to, finds the term's position in index.txt, and reads
    just that line. Only the postings of the query terms are ever read.
  - Candidate pages are found by intersecting the postings of the query terms,
    starting with the rarest term.
  - Ranking: each term gets the weight
        (1 + log10 tf) + IMPORTANT_WORD_BOOST * log10(1 + imp)
    multiplied by its idf, log10(N / df). The weights are summed per page, the
    500 best pages are re-ranked with a blend of cosine similarity and the
    normalized tf-idf sum (0.3 / 0.7), and the top 5 are shown.
    IMP_BOOST (the weight of important text) is set at the top of search.py.