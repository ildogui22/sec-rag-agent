import os
import re
from bs4 import BeautifulSoup
FILING_TYPE = "10-K"

FILINGS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "filings", "sec-edgar-filings")

SECTIONS = {
    "item_1a": [r"item\s+1a[\.\s]*risk factors", r"risk factors\s{1,5}the following"],
    "item_7": [r"item\s+7[\.\s]*management.{0,50}discussion", r"management.{0,50}discussion.{0,50}analysis"],
}

SECTION_ENDS = {
    "item_1a": r"item\s+1b|unresolved staff comments",
    "item_7": r"item\s+7a|quantitative.{0,30}qualitative",
}


# extract raw html from files
def _extract_html_from_submission(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    # The main 10-K document is between <TEXT> and </TEXT> inside the first <TYPE>10-K block
    match = re.search(rf"<TYPE>{FILING_TYPE}.*?<TEXT>(.*?)</TEXT>", content, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else content

# extracts readable text from html
def _clean_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# extracts needed sections (item_1a and item_7)
def _extract_section(text: str, start_patterns: list, end_pattern: str) -> str:
    text_lower = text.lower()
    best = ""
    for start_pattern in start_patterns:
        matches = list(re.finditer(start_pattern, text_lower))
        for match in matches:
            end_match = re.search(end_pattern, text_lower[match.end():])
            if end_match:
                candidate = text[match.start(): match.end() + end_match.start()]
            else:
                candidate = text[match.start(): match.start() + 50000]
            if len(candidate) > len(best):
                best = candidate
    return best


def parse_filing(ticker: str) -> dict:
    ticker_dir = os.path.join(FILINGS_DIR, ticker, FILING_TYPE)
    if not os.path.exists(ticker_dir):
        raise FileNotFoundError(f"No {FILING_TYPE} filing found for {ticker}. Run the downloader first.")

    filing_dir = sorted(os.listdir(ticker_dir))[-1]
    filepath = os.path.join(ticker_dir, filing_dir, "full-submission.txt")

    html = _extract_html_from_submission(filepath)
    text = _clean_html(html)

    return {
        "ticker": ticker,
        "item_1a": _extract_section(text, SECTIONS["item_1a"], SECTION_ENDS["item_1a"]),
        "item_7": _extract_section(text, SECTIONS["item_7"], SECTION_ENDS["item_7"]),

    }


if __name__ == "__main__":
    for ticker in ["NVDA", "AMD", "INTC"]:
        result = parse_filing(ticker)
        print(f"\n{ticker} — Item 1A: {len(result['item_1a'])} chars, Item 7: {len(result['item_7'])} chars")
        print(f"Item 1A preview: {result['item_1a'][:300]}")
