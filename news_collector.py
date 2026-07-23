import requests
from bs4 import BeautifulSoup
from datetime import datetime
import pickle
import warnings

warnings.filterwarnings("ignore")


class NewsCollector:
    def __init__(self):
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }

    def fetch_from_shahrekhabar(self, section="economic", max_items=30):
        sections = {
            "economic": "https://www.shahrekhabar.com/%D8%A7%D8%AE%D8%A8%D8%A7%D8%B1-%D8%A7%D9%82%D8%AA%D8%B5%D8%A7%D8%AF%DB%8C",
            "news": "https://www.shahrekhabar.com/%D8%A7%D8%AE%D8%A8%D8%A7%D8%B1-%D8%B3%DB%8C%D8%A7%D8%B3%DB%8C",
        }

        url = sections.get(section, sections["economic"])
        try:
            response = requests.get(url, headers=self.headers, timeout=15)
            if response.status_code != 200:
                return []

            soup = BeautifulSoup(response.text, "html.parser")
            news_list = []

            for a in soup.find_all("a"):
                href = a.get("href", "")
                text = a.get_text(strip=True)
                if text and len(text) > 25 and "/news/" in href:
                    news_list.append({
                        "title": text,
                        "source": "شهر خبر",
                        "date": datetime.now().strftime("%Y-%m-%d"),
                    })
                    if len(news_list) >= max_items:
                        break

            return news_list
        except Exception as e:
            print(f"Error fetching from Shahrekhabar: {e}")
            return []

    def fetch_gold_news(self):
        print("Fetching economic news...")

        all_news = []

        
        print("  Trying Shahrekhabar economic section...")
        news = self.fetch_from_shahrekhabar("economic", max_items=20)
        all_news.extend(news)

       
        if len(all_news) < 10:
            print("  Trying Shahrekhabar news section...")
            news = self.fetch_from_shahrekhabar("news", max_items=15)
            all_news.extend(news)

        if not all_news:
            print("No news fetched, using sample data...")
            all_news = self.get_sample_news()

        print(f"Fetched {len(all_news)} news items")
        return all_news

    def get_sample_news(self):
        return [
            {"title": "Gold prices rise as investors seek safe-haven assets amid economic uncertainty", "source": "Sample", "date": datetime.now().strftime("%Y-%m-%d")},
            {"title": "Federal Reserve signals potential rate cuts, boosting gold outlook", "source": "Sample", "date": datetime.now().strftime("%Y-%m-%d")},
            {"title": "Central banks increase gold reserves amid geopolitical tensions", "source": "Sample", "date": datetime.now().strftime("%Y-%m-%d")},
            {"title": "Gold hits new highs as inflation concerns persist globally", "source": "Sample", "date": datetime.now().strftime("%Y-%m-%d")},
            {"title": "Dollar weakness supports gold prices in international markets", "source": "Sample", "date": datetime.now().strftime("%Y-%m-%d")},
        ]

    def save_news(self, news, filename="news_data.pkl"):
        with open(filename, "wb") as f:
            pickle.dump(news, f)
        print(f"Saved {len(news)} news items to {filename}")


if __name__ == "__main__":
    collector = NewsCollector()
    news = collector.fetch_gold_news()
    collector.save_news(news)
