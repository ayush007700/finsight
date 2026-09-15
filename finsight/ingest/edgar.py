"""A small, well-behaved SEC EDGAR client.

SEC's fair-access policy requires a descriptive User-Agent carrying a real
contact address, and caps automated clients at 10 requests/second. Exceeding
either gets the IP blocked, so the rate limit is enforced here rather than
left to each caller to remember.

Reference: https://www.sec.gov/os/webmaster-faq#developers
"""

from __future__ import annotations

import threading
import time
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from finsight.config import get_settings

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


class _RateLimiter:
    """Minimum-interval limiter, safe to share across threads."""

    def __init__(self, requests_per_second: float) -> None:
        self._min_interval = 1.0 / requests_per_second
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            elapsed = time.monotonic() - self._last_call
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


class EdgarClient:
    def __init__(self) -> None:
        settings = get_settings()
        self._limiter = _RateLimiter(settings.sec_max_requests_per_second)
        self._client = httpx.Client(
            headers={
                "User-Agent": settings.sec_user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "EdgarClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((httpx.HTTPError,)),
        reraise=True,
    )
    def _get(self, url: str) -> httpx.Response:
        self._limiter.wait()
        response = self._client.get(url)
        # 403 from EDGAR almost always means the User-Agent was rejected;
        # retrying will not help, so surface it immediately with a hint.
        if response.status_code == 403:
            raise RuntimeError(
                f"SEC returned 403 for {url}. Set FINSIGHT_SEC_USER_AGENT to a "
                "descriptive string containing a real contact email."
            )
        response.raise_for_status()
        return response

    def get_json(self, url: str) -> Any:
        return self._get(url).json()

    def get_text(self, url: str) -> str:
        return self._get(url).text

    # ------------------------------------------------------------------ API

    def company_tickers(self) -> dict[str, dict]:
        """All SEC-registered tickers, keyed by row index."""
        return self.get_json(COMPANY_TICKERS_URL)

    def submissions(self, cik: int) -> dict:
        """Company metadata plus the most recent ~1000 filings."""
        return self.get_json(SUBMISSIONS_URL.format(cik=cik))

    def company_facts(self, cik: int) -> dict:
        """Every XBRL fact the company has ever tagged, by taxonomy and tag."""
        return self.get_json(COMPANY_FACTS_URL.format(cik=cik))

    def filing_document(self, cik: int, accession_no: str, document: str) -> str:
        url = self.document_url(cik, accession_no, document)
        return self.get_text(url)

    @staticmethod
    def document_url(cik: int, accession_no: str, document: str) -> str:
        return ARCHIVE_URL.format(
            cik=cik,
            accession=accession_no.replace("-", ""),
            document=document,
        )
