import yfinance as yf
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


class YFinanceInput(BaseModel):
    ticker: str = Field(..., description="The ticker symbol of the company eg: AAPL.")
    history_num: int = Field(6, description="The amount of history to fetch, combined with history_unit eg: 6.")
    history_unit: str = Field('mo', description="The unit for the history period, one of: d, mo, y.")


class YFinanceOutput(BaseModel):
    ticker: str = Field(..., description="The ticker symbol of the company.")
    current_price: Optional[float] = Field(None, description="The current market price of the stock.")
    analyst_price_targets: Optional[Dict[str, Any]] = Field(None, description="Analyst price targets (low, high, mean, median, current).")
    history: Optional[List[Dict[str, Any]]] = Field(None, description="Historical OHLCV price records for the requested period.")
    quarterly_income_statement: Optional[Dict[str, Any]] = Field(None, description="The most recent quarterly income statement, keyed by period.")


def _df_to_records(df):
    if df is None or getattr(df, 'empty', True):
        return None
    df = df.reset_index()
    df.columns = [str(c) for c in df.columns]
    return [
        {k: (v.isoformat() if hasattr(v, 'isoformat') else v) for k, v in row.items()}
        for row in df.to_dict('records')
    ]


def _df_to_dict(df):
    if df is None or getattr(df, 'empty', True):
        return None
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    df.index = [str(i) for i in df.index]
    return df.to_dict()


class YFinance:
    def __init__(self):
        self.data = None
        self.info = None

    def load(self, ticker: str):
        self.data = yf.Ticker(ticker)
        self.info = self.data.get_info()
        return self

    def current_price(self):
        return self.info.get('currentPrice')

    def history(self, num: int, unit: str = 'mo'):
        if unit not in ['d', 'mo', 'y']:
            raise ValueError('Invalid unit, must be one of: d, mo, y')
        period = f'{num}{unit}'
        try:
            return self.data.history(period=period)
        except Exception as e:
            print(f'Error fetching history for period {period}: {e}')
            return None

    def analyst_price_targets(self):
        return self.data.analyst_price_targets

    def quarterly_statement(self):
        return self.data.quarterly_income_stmt

    def run(self, input: YFinanceInput) -> YFinanceOutput:
        self.load(input.ticker)
        return YFinanceOutput(
            ticker=input.ticker,
            current_price=self.current_price(),
            analyst_price_targets=self.analyst_price_targets(),
            history=_df_to_records(self.history(input.history_num, input.history_unit)),
            quarterly_income_statement=_df_to_dict(self.quarterly_statement()),
        )
