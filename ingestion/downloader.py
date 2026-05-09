import os
from sec_edgar_downloader import Downloader
from config import COMPANIES, FILING_YEAR

FILING_TYPE = "10-K"

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data/filings")

# downloads filing using SEC package
# change companies and years lists in config.py
def download_filing(ticker: str, year: int = FILING_YEAR) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    dl = Downloader("FinancialResearchAssistant", "research@example.com", DATA_DIR)
    dl.get(FILING_TYPE, ticker, after=f"{year - 1}-12-31", before=f"{year}-12-31")
    print(f"Downloaded 10-K for {ticker} ({year})")


def download_all(year: int = FILING_YEAR) -> None:
    for ticker in COMPANIES:
        download_filing(ticker, year)


if __name__ == "__main__":
    download_all()
