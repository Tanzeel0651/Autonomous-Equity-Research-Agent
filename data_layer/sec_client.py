import os
import requests
from functools import wraps
import time
from pydantic import BaseModel, Field
from typing import List


def rate_limiter(max_requests_per_second):
    def decorator(func):
        interval = 1.0 / max_requests_per_second
        last_request_time = 0.0
        @wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal last_request_time
            current_time = time.time()
            elapsed_time = current_time - last_request_time
            wait_time = interval - elapsed_time
            if wait_time > 0:
                time.sleep(wait_time)
            last_request_time = time.time()
            return func(*args, **kwargs)
        return wrapper
    return decorator


class SECClientInput(BaseModel):
    ticker: str = Field(..., description="The ticker symbol of the company.")
    form_type: list = Field(..., description="The type of form to fetch eg: 10-K, 10-Q.")
    max_docs: int = Field(3, description="The maximum number of documents to fetch of each form_type.")

class SECClientOutput(BaseModel):
    name: str = Field(..., description="The name of the company.")
    form_type: str = Field(..., description="The type of form fetched eg: 10-K, 10-Q.")
    accession_number: str = Field(..., description="The accession number of the form.")
    primary_document: str = Field(..., description="The primary document name of the form.")
    path: str = Field(..., description="The path to the downloaded form.")


class SECClient:
    # SEC EDGAR requires a descriptive User-Agent with real contact info on every
    # request (https://www.sec.gov/os/webmaster-faq#developers). Set SEC_USER_AGENT
    # in your environment to "Your Name your-email@example.com".
    # SEC blocks requests whose User-Agent has no contact email, so the default
    # includes one; override SEC_USER_AGENT with your own name + email.
    USER_AGENT = os.environ.get(
        "SEC_USER_AGENT", "Autonomous Equity Research Agent contact@example.com"
    )
    SAVE_PATH = "data/"

    TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

    def __init__(self, user_agent=None, save_path=None):
        self.user_agent = user_agent or self.USER_AGENT
        self.save_path = save_path or self.SAVE_PATH
        self._ticker_map = None  # cached ticker -> CIK map

    @rate_limiter(max_requests_per_second=10)
    def requester(self, url, headers=None, params=None, data=None, method="GET", to_json=True):
        headers = headers or {"User-Agent": self.user_agent}
        try:
            response = requests.request(method, url, headers=headers, params=params, data=data)
            response.raise_for_status()
            if to_json:
                return response.json()
            return response
        except requests.RequestException as e:
            print(f"Error fetching data from {url}: {e}")
            return None

    def _load_ticker_map(self):
        """Fetch and cache SEC's official ticker -> CIK mapping."""
        if self._ticker_map is None:
            data = self.requester(self.TICKERS_URL)
            if data is None:
                return None
            # company_tickers.json is keyed by index: {"0": {"cik_str", "ticker", "title"}, ...}
            self._ticker_map = {
                entry["ticker"].upper(): entry["cik_str"]
                for entry in data.values()
            }
        return self._ticker_map

    def fetch_cik(self, ticker):
        mapping = self._load_ticker_map()
        if mapping is None:
            return None
        cik = mapping.get(ticker.upper())
        if cik is None:
            print(f"No CIK found for {ticker}")
            return None
        return str(cik).zfill(10)

    def get_submissions(self, cik: str, form_type: list, max_docs: int):
        url = f'https://data.sec.gov/submissions/CIK{cik}.json'
        try:
            data = self.requester(url)
            if data is None:
                return []
        except requests.RequestException as e:
            print(f"Error fetching forms for CIK {cik}: {e}")
            return []

        recent = data['filings']['recent']
        res = []
        for i, form in enumerate(recent.get('form', [])):
            if form and form in form_type and sum([1 for entry in res if entry['form_type'] == form]) < max_docs:
                res.append({
                    'index': i,
                    'name': data['name'],
                    'form_type': form,
                    'accession_number': recent.get('accessionNumber', [])[i].replace('-', ''),
                    'primary_document': recent.get('primaryDocument', [])[i]
                })

        return res

    def get_forms(self, cik: str, form_metadata: dict):
        def _get_url(accession_number: str, primary_document: str):
            return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession_number}/{primary_document}"

        result = []
        for form in form_metadata:
            access_number = form['accession_number']
            file_name = form['primary_document']
            try:
                data = self.requester(_get_url(access_number, file_name), to_json=False)
                if data is None:
                    continue
                response = data.content.decode('utf-8')
                clean_name = file_name.replace('-', '')
                path = self.save_path + f'{form["name"]}_{clean_name}_{form["form_type"]}.json'
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(response)
                    form['path'] = path
                    result.append(form)
                    print('Fetching form:', path)
            except requests.RequestException as e:
                print(f"Error fetching form {form['name']} ({file_name}): {e}")
                continue
        return result

    def run(self, input: SECClientInput) -> List[SECClientOutput]:
        cik = self.fetch_cik(input.ticker)
        if not cik:
            print(f"No CIK found for {input.ticker}")
            return []
        forms = self.get_submissions(cik, input.form_type, input.max_docs)
        if not forms:
            print(f"No forms found for {input.ticker}")
            return []
        downloaded = self.get_forms(cik, forms)
        return [SECClientOutput(**form) for form in downloaded]

