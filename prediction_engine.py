import numpy as np
import pandas as pd
from datetime import datetime


def compute_sentiment_impact(analyzed_news):
    if not analyzed_news:
        return 0.0

    scores = []
    for news in analyzed_news:
        analysis = news.get("analysis", {})
        score = analysis.get("score", 0)
        scores.append(score)

    if not scores:
        return 0.0

    avg_score = np.mean(scores)
    sentiment_impact = avg_score * 0.03
    return sentiment_impact


def combine_predictions(ml_prediction, sentiment_impact, weights=None):
    if weights is None:
        weights = {"ml": 0.7, "sentiment": 0.3}

    ml_change = ml_prediction.get("change_percent", 0) / 100
    combined_change = weights["ml"] * ml_change + weights["sentiment"] * sentiment_impact

    return {
        "ml_prediction": ml_prediction,
        "sentiment_impact": sentiment_impact,
        "combined_change": combined_change,
        "combined_change_percent": combined_change * 100,
    }


def generate_text_explanation(current_price, predicted_price, change_percent, sentiment_impact, analyzed_news, model_name="ML"):
    positive_count = sum(1 for n in analyzed_news if n.get("analysis", {}).get("sentiment") == "positive")
    negative_count = sum(1 for n in analyzed_news if n.get("analysis", {}).get("sentiment") == "negative")
    neutral_count = sum(1 for n in analyzed_news if n.get("analysis", {}).get("sentiment") == "neutral")
    total = len(analyzed_news) if analyzed_news else 1

    direction = "افزایش" if change_percent > 0 else "کاهش"
    strength = "زیاد" if abs(change_percent) > 2 else "متوسط" if abs(change_percent) > 0.5 else "کم"

    explanation = f"""
**تحلیل پیش‌بینی قیمت طلا**

**مدل استفاده‌شده:** {model_name}

**قیمت فعلی:** ${current_price:,.2f}
**قیمت پیش‌بینی‌شده:** ${predicted_price:,.2f}
**تغییر پیش‌بینی‌شده:** {change_percent:+.2f}% ({direction} {strength})

**تحلیل اخبار:**
- اخبار مثبت: {positive_count} ({positive_count/total*100:.0f}%)
- اخبار منفی: {negative_count} ({negative_count/total*100:.0f}%)
- اخبار خنثی: {neutral_count} ({neutral_count/total*100:.0f}%)
- شاخص احساسات: {sentiment_impact*100:+.2f}%

**تفسیر:**
{"بازار طلا تحت تأثیر اخبار مثبت اقتصادی قرار دارد و انتظار می‌رود قیمت افزایش یابد." if sentiment_impact > 0.001 else "بازار طلا تحت تأثیر اخبار منفی اقتصادی قرار دارد و انتظار می‌رود قیمت کاهش یابد." if sentiment_impact < -0.001 else "بازار طلا در وضعیت خنثی قرار دارد و تغییرات قابل توجهی پیش‌بینی نمی‌شود."}

{"نکته: پیش‌بینی بر اساس ترکیب مدل‌های یادگیری ماشین و تحلیل احساسات اخبار اقتصادی ارائه شده است."}
"""
    return explanation.strip()
