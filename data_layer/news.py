import os
import os
from newsapi import NewsApiClient
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import date, timedelta

# NewsAPI's free plan only serves articles from roughly the last month
MAX_LOOKBACK_DAYS = 29


def _earliest_allowed_date():
    return date.today() - timedelta(days=MAX_LOOKBACK_DAYS)


class NewsInput(BaseModel):
    search_term: str = Field(..., description="The keyword or phrase to search news articles for.")
    sources: Optional[str] = Field(None, description="Comma-separated news source ids to restrict the search to. Defaults to all available sources.")
    domains: Optional[str] = Field(None, description="Comma-separated domains (eg: bbc.co.uk) to restrict the search to.")
    from_date: Optional[str] = Field(None, description="The earliest publication date for articles, in YYYY-MM-DD format. Only about the last month is available; earlier dates are clamped to the earliest allowed date automatically.")
    to: str = Field('2027-01-01', description="The latest publication date for articles, in YYYY-MM-DD format.")
    language: str = Field('en', description="The 2-letter ISO-639-1 language code of the articles.")
    sort_by: str = Field('relevancy', description="The article ordering: relevancy, popularity or publishedAt.")
    max_articles: int = Field(10, description="The maximum number of articles to return.")


class NewsOutput(BaseModel):
    source: Optional[str] = Field(None, description="The name of the news source that published the article.")
    author: Optional[str] = Field(None, description="The author of the article.")
    title: Optional[str] = Field(None, description="The headline of the article.")
    description: Optional[str] = Field(None, description="A short description or snippet of the article.")
    url: Optional[str] = Field(None, description="The direct URL to the article.")
    published_at: Optional[str] = Field(None, description="The publication date and time of the article.")
    content: Optional[str] = Field(None, description="The (truncated) content of the article.")


class News:
    def __init__(self):
        self.newsapi = NewsApiClient(api_key=os.getenv('NEWS_API_KEY'))

    def get_sources(self):
        sources = self.newsapi.get_sources()
        return ','.join([x['id'] for x in sources['sources']])

    def get_top_headlines(self, search_term, sources = None, category = "business", country = "us", language = "en"):
        sources = sources or self.get_sources()
        params = {
            'q': search_term,
            'language': language
        }
        if sources:
            params['sources'] = sources
        else:
            params['category'] = category
            params['country'] = country

        return self.newsapi.get_top_headlines(params=params)

    def get_everything(self, search_term, sources = None, domains = None, from_date = None, to = '2027-01-01', language = "en", sort_by = "relevancy", max_articles = 10):
        sources = sources or self.get_sources()
        earliest = _earliest_allowed_date()
        if from_date:
            try:
                requested = date.fromisoformat(from_date)
            except ValueError:
                requested = earliest
            from_param = max(requested, earliest).isoformat()
        else:
            from_param = earliest.isoformat()
        try:
            articles = self.newsapi.get_everything(
                q = search_term,
                sources = sources,
                domains = domains,
                from_param = from_param,
                to = to,
                language = language,
                sort_by = sort_by,
                page_size = max_articles
            )
            return articles
        except Exception as e:
            print(f'Error fetching news: {e}')
            return None

    def run(self, input: NewsInput) -> List[NewsOutput]:
        articles = self.get_everything(
            search_term=input.search_term,
            sources=input.sources,
            domains=input.domains,
            from_date=input.from_date,
            to=input.to,
            language=input.language,
            sort_by=input.sort_by,
            max_articles=input.max_articles,
        )
        if not articles:
            return []
        results = []
        for article in articles.get('articles', []):
            results.append(NewsOutput(
                source=(article.get('source') or {}).get('name'),
                author=article.get('author'),
                title=article.get('title'),
                description=article.get('description'),
                url=article.get('url'),
                published_at=article.get('publishedAt'),
                content=article.get('content'),
            ))
        return results
