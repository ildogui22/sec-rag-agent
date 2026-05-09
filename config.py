COMPANIES = {
    "NVDA": "NVIDIA",
    "AMD": "AMD",
    "INTC": "Intel",
}

FILING_YEAR = 2023    # change to fetch more recent filings

TOP_K = 5 # number of chunks to retrieve per company
CHUNK_SIZE = 500 # words per chunk
CHUNK_OVERLAP = 50 # overlap between consecutive chunks

EMBEDDING_MODEL = "text-embedding-3-small"
GENERATION_MODEL = "gpt-4o-mini"
CRITIC_MODEL = "gpt-4o"
