import requests
import json
import time
from config import NARA_API_KEY, NARA_BASE_URL, NARA_MODEL


class SentimentAnalyzer:
    def __init__(self):
        self.api_key = NARA_API_KEY
        self.base_url = NARA_BASE_URL
        self.model = NARA_MODEL

    def call_api(self, prompt):
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=30)
            if response.status_code == 200:
                data = response.json()
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"API error: {e}")
        return None

    def analyze(self, text):
        prompt = f"""Analyze this news headline and determine its impact on gold prices.
Return ONLY a JSON object, no other text.

News: "{text}"

Return JSON format:
{{
    "sentiment": "positive" or "negative" or "neutral",
    "score": a number between -1 and +1 (impact on gold price),
    "impact": "high" or "medium" or "low",
    "reason": "brief explanation in Persian"
}}"""

        response = self.call_api(prompt)
        if response:
            try:
                start = response.find("{")
                end = response.rfind("}") + 1
                if start != -1 and end != -1:
                    return json.loads(response[start:end])
            except json.JSONDecodeError:
                pass

        return self._mock_analysis(text)

    def _mock_analysis(self, text):
        positive_words = ["افزایش", "صعود", "مثبت", "رشد", "بهبود", "افزایش یافت", "بالا رفت", "رونق", "تقاضا"]
        negative_words = ["کاهش", "نزول", "منفی", "افت", "سقوط", "کاهش یافت", "پایین آمد", "رکود", "ترس"]

        positive_count = sum(1 for word in positive_words if word in text)
        negative_count = sum(1 for word in negative_words if word in text)

        if positive_count > negative_count:
            score = min(0.5 + (positive_count - negative_count) * 0.1, 1.0)
            return {"sentiment": "positive", "score": round(score, 2), "impact": "high" if score > 0.7 else "medium", "reason": "خبر حاوی کلمات مثبت درباره طلا است"}
        elif negative_count > positive_count:
            score = max(-0.5 - (negative_count - positive_count) * 0.1, -1.0)
            return {"sentiment": "negative", "score": round(score, 2), "impact": "high" if score < -0.7 else "medium", "reason": "خبر حاوی کلمات منفی درباره طلا است"}
        else:
            return {"sentiment": "neutral", "score": 0.0, "impact": "low", "reason": "خبر خنثی است یا اطلاعات کافی ندارد"}

    def analyze_batch(self, news_list):
        results = []
        total = len(news_list)
        for i, news in enumerate(news_list, 1):
            print(f"  Analyzing news {i}/{total}...")
            analysis = self.analyze(news["title"])
            news["analysis"] = analysis
            results.append(news)
            time.sleep(0.5)
        return results

    def get_summary_stats(self, analyzed_news):
        stats = {"total": len(analyzed_news), "positive": 0, "negative": 0, "neutral": 0, "scores": []}

        for news in analyzed_news:
            analysis = news.get("analysis", {})
            sentiment = analysis.get("sentiment", "neutral")
            score = analysis.get("score", 0)
            stats[sentiment] = stats.get(sentiment, 0) + 1
            stats["scores"].append(score)

        stats["avg_score"] = round(sum(stats["scores"]) / len(stats["scores"]), 3) if stats["scores"] else 0
        stats["sentiment_index"] = round((stats["positive"] - stats["negative"]) / max(stats["total"], 1), 3)

        return stats


if __name__ == "__main__":
    from news_collector import NewsCollector

    collector = NewsCollector()
    news = collector.fetch_gold_news()

    analyzer = SentimentAnalyzer()
    analyzed = analyzer.analyze_batch(news)

    import pickle

    with open("analyzed_news.pkl", "wb") as f:
        pickle.dump(analyzed, f)

    print("\nSentiment analysis complete!")
    stats = analyzer.get_summary_stats(analyzed)
    print(f"Stats: {stats}")
