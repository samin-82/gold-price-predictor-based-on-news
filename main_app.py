import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pickle
import os
from datetime import datetime, timedelta

from data_collector import download_gold_data, save_data, load_data
from data_preprocessor import handle_missing_values, descriptive_statistics, compute_correlation_matrix, detect_trends
from feature_engineer import full_feature_engineering
from models_classical import run_all_classical_models
from models_lstm import train_lstm
from news_collector import NewsCollector
from sentiment_analyzer import SentimentAnalyzer
from prediction_engine import compute_sentiment_impact, combine_predictions, generate_text_explanation

st.set_page_config(
    page_title="Gold Price Prediction System",
    page_icon="gold",
    layout="wide",
)

st.title("Gold Price Prediction System")
st.caption("Combining ML Models, LSTM, and News Sentiment Analysis")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Go to:", ["Data Collection", "EDA & Preprocessing", "Feature Engineering", "Model Training", "Prediction", "News Analysis"])

    st.divider()
    st.header("Settings")
    if st.button("Download Fresh Data"):
        with st.spinner("Downloading gold data..."):
            try:
                df = download_gold_data()
                save_data(df)
                st.success(f"Downloaded {len(df)} rows")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")


if page == "Data Collection":
    st.header("Data Collection")

    data_file = "gold_data.csv"
    if os.path.exists(data_file):
        df = load_data(data_file)
        st.success(f"Data loaded: {len(df)} rows from {df['Date'].min().date()} to {df['Date'].max().date()}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", len(df))
        col2.metric("Columns", len(df.columns))
        col3.metric("Date Range", f"{(df['Date'].max() - df['Date'].min()).days} days")
        col4.metric("Latest Price", f"${df['Gold_Close'].iloc[-1]:,.2f}")

        show_all = st.checkbox("Show all rows", value=False)
        if show_all:
            st.dataframe(df, height=600)
        else:
            st.dataframe(df.tail(50), height=400)
    else:
        st.warning("No data file found. Click 'Download Fresh Data' in the sidebar.")

    if st.button("Download & Process Data"):
        with st.spinner("This may take a minute..."):
            df = download_gold_data()
            save_data(df)
            st.success("Data downloaded successfully!")
            st.rerun()


elif page == "EDA & Preprocessing":
    st.header("EDA & Preprocessing")

    if not os.path.exists("gold_data.csv"):
        st.warning("Please download data first from the Data Collection page.")
        st.stop()

    df = load_data("gold_data.csv")

    tab1, tab2, tab3, tab4 = st.tabs(["Descriptive Stats", "Price Chart", "Correlation Matrix", "Trends"])

    with tab1:
        st.subheader("Descriptive Statistics")
        df_clean = handle_missing_values(df.copy())
        desc_stats = descriptive_statistics(df_clean)
        st.dataframe(desc_stats.round(4))

    with tab2:
        st.subheader("Gold Price History")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Price", "Volume"), vertical_spacing=0.08, row_heights=[0.7, 0.3])
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Gold_Close"], name="Gold Close", line=dict(color="gold")), row=1, col=1)
        if "Silver_Close" in df.columns:
            fig.add_trace(go.Scatter(x=df["Date"], y=df["Silver_Close"], name="Silver Close", line=dict(color="silver")), row=1, col=1)
        if "Gold_Volume" in df.columns:
            fig.add_trace(go.Bar(x=df["Date"], y=df["Gold_Volume"], name="Volume", marker_color="rgba(255,215,0,0.3)"), row=2, col=1)
        fig.update_layout(height=600, title_text="Gold Price & Volume")
        st.plotly_chart(fig, width="stretch")

    with tab3:
        st.subheader("Correlation Matrix")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Feature Correlation Matrix")
        fig.update_layout(height=700)
        st.plotly_chart(fig, width="stretch")

        st.write("Top Correlations with Gold_Close:")
        gold_corr = corr["Gold_Close"].drop("Gold_Close").abs().sort_values(ascending=False).head(10)
        st.dataframe(gold_corr)

    with tab4:
        st.subheader("Trend Analysis")
        df_clean = handle_missing_values(df.copy())
        trends = detect_trends(df_clean)

        col1, col2, col3 = st.columns(3)
        col1.metric("Overall Trend", trends["overall_trend"].title())
        col2.metric("Period Return", f"{trends['period_return']:.2f}%")
        col3.metric("Volatility", f"{trends['volatility']:.2f}%")

        col4, col5, col6 = st.columns(3)
        col4.metric("Max Price", f"${trends['max_price']:,.2f}")
        col5.metric("Min Price", f"${trends['min_price']:,.2f}")
        col6.metric("Avg Price", f"${trends['avg_price']:,.2f}")


    tab1, tab2, tab3, tab4 = st.tabs(["Descriptive Stats", "Price Chart", "Correlation Matrix", "Trends"])

    with tab1:
        st.subheader("Descriptive Statistics")
        df_clean = handle_missing_values(df.copy())
        desc_stats = descriptive_statistics(df_clean)
        st.dataframe(desc_stats.round(4))

    with tab2:
        st.subheader("Gold Price History")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Price", "Volume"), vertical_spacing=0.08, row_heights=[0.7, 0.3])
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Gold_Close"], name="Gold Close", line=dict(color="gold")), row=1, col=1)
        if "Silver_Close" in df.columns:
            fig.add_trace(go.Scatter(x=df["Date"], y=df["Silver_Close"], name="Silver Close", line=dict(color="silver")), row=1, col=1)
        if "Gold_Volume" in df.columns:
            fig.add_trace(go.Bar(x=df["Date"], y=df["Gold_Volume"], name="Volume", marker_color="rgba(255,215,0,0.3)"), row=2, col=1)
        fig.update_layout(height=600, title_text="Gold Price & Volume")
        st.plotly_chart(fig, width="stretch")

    with tab3:
        st.subheader("Correlation Matrix")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Feature Correlation Matrix")
        fig.update_layout(height=700)
        st.plotly_chart(fig, width="stretch")

        st.write("Top Correlations with Gold_Close:")
        gold_corr = corr["Gold_Close"].drop("Gold_Close").abs().sort_values(ascending=False).head(10)
        st.dataframe(gold_corr)

    with tab4:
        st.subheader("Trend Analysis")
        df_clean = handle_missing_values(df.copy())
        trends = detect_trends(df_clean)

        col1, col2, col3 = st.columns(3)
        col1.metric("Overall Trend", trends["overall_trend"].title())
        col2.metric("Period Return", f"{trends['period_return']:.2f}%")
        col3.metric("Volatility", f"{trends['volatility']:.2f}%")

        col4, col5, col6 = st.columns(3)
        col4.metric("Max Price", f"${trends['max_price']:,.2f}")
        col5.metric("Min Price", f"${trends['min_price']:,.2f}")
        col6.metric("Avg Price", f"${trends['avg_price']:,.2f}")

    if st.button("Save Processed Data for Next Steps"):
        with st.spinner("Processing..."):
            df_clean = handle_missing_values(df.copy())
            desc_stats = descriptive_statistics(df_clean)
            corr_matrix = compute_correlation_matrix(df_clean)
            trends = detect_trends(df_clean)
            save_data(df_clean, "gold_data_processed.csv")
            st.success("Processed data saved!")


elif page == "Feature Engineering":
    st.header("Feature Engineering")

    if not os.path.exists("gold_data.csv"):
        st.warning("Please download data first.")
        st.stop()

    df = load_data("gold_data.csv")

    if st.button("Run Feature Engineering"):
        with st.spinner("Engineering features..."):
            df_clean = handle_missing_values(df.copy())
            df_features = full_feature_engineering(df_clean)
            df_features.to_csv("gold_data_features.csv", index=False)
            st.session_state["df_features"] = df_features
            st.success(f"Created {len(df_features.columns)} features from {len(df_features)} rows")

    if "df_features" in st.session_state or os.path.exists("gold_data_features.csv"):
        if "df_features" not in st.session_state:
            st.session_state["df_features"] = pd.read_csv("gold_data_features.csv")
        df_features = st.session_state["df_features"]

        st.subheader("Feature Summary")
        st.write(f"Total features: {len(df_features.columns)}")
        st.write(f"Samples: {len(df_features)}")

        feature_categories = {
            "Price": [c for c in df_features.columns if "Gold" in c or "Silver" in c or "Oil" in c],
            "Rolling": [c for c in df_features.columns if "MA" in c or "STD" in c or "Min" in c or "Max" in c],
            "Lag": [c for c in df_features.columns if "lag" in c],
            "Return": [c for c in df_features.columns if "ret" in c],
            "Volatility": [c for c in df_features.columns if "Volatility" in c],
            "Momentum": [c for c in df_features.columns if "RSI" in c or "MACD" in c],
            "Date": [c for c in df_features.columns if c in ["DayOfWeek", "Month", "Quarter", "DayOfYear"]],
            "Target": [c for c in df_features.columns if c in ["Target", "Target_Return"]],
        }

        for cat, cols in feature_categories.items():
            if cols:
                st.write(f"**{cat}** ({len(cols)} features): {', '.join(cols[:8])}{'...' if len(cols) > 8 else ''}")

        st.dataframe(df_features.head(10))


elif page == "Model Training":
    st.header("Model Training & Comparison")

    if not os.path.exists("gold_data_features.csv"):
        st.warning("Please run Feature Engineering first.")
        st.stop()

    df_features = pd.read_csv("gold_data_features.csv")

    tab1, tab2, tab3 = st.tabs(["Classical Models", "LSTM", "Comparison"])

    with tab1:
        st.subheader("Classical ML Models")
        if st.button("Train Classical Models"):
            with st.spinner("Training models..."):
                output = run_all_classical_models(df_features)
                st.session_state["classical_output"] = output
                st.success("Training complete!")

        if "classical_output" in st.session_state:
            output = st.session_state["classical_output"]
            st.dataframe(output["comparison"])

            for model_name, results in output["results"].items():
                with st.expander(f"{model_name} Details"):
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("R2", results["R2"])
                    col2.metric("RMSE", results["RMSE"])
                    col3.metric("MAE", results["MAE"])
                    col4.metric("MAPE", f"{results['MAPE']}%")
                    st.write(f"CV Mean R2: {results['CV_Mean_R2']} (+/- {results['CV_Std_R2']})")

            st.subheader("Predictions vs Actual")
            y_test = output["y_test"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=y_test, name="Actual", line=dict(color="blue")))
            for model_name, y_pred in output["predictions"].items():
                fig.add_trace(go.Scatter(y=y_pred, name=model_name, line=dict(dash="dash")))
            fig.update_layout(title="Model Predictions vs Actual Values", xaxis_title="Sample", yaxis_title="Price")
            st.plotly_chart(fig, width="stretch")

    with tab2:
        st.subheader("LSTM Model")
        seq_length = st.slider("Sequence Length", 3, 20, 5)
        epochs = st.slider("Epochs", 10, 100, 30)

        if st.button("Train LSTM"):
            feature_cols = [c for c in df_features.columns if c not in ["Target", "Target_Return", "Date"]]
            progress_bar = st.progress(0, text="Starting LSTM training...")

            def update_progress(current, total):
                progress_bar.progress(current / total, text=f"Epoch {current}/{total}")

            lstm_output = train_lstm(df_features, feature_cols, seq_length=seq_length, epochs=epochs, progress_callback=update_progress)
            st.session_state["lstm_output"] = lstm_output
            progress_bar.progress(1.0, text="Training complete!")
            st.success("LSTM training complete!")

        if "lstm_output" in st.session_state:
            lstm_output = st.session_state["lstm_output"]
            results = lstm_output["results"]
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("R2", results["R2"])
            col2.metric("RMSE", results["RMSE"])
            col3.metric("MAE", results["MAE"])
            col4.metric("MAPE", f"{results['MAPE']}%")

            fig = make_subplots(rows=1, cols=2, subplot_titles=("Actual vs Predicted", "Training Loss"))
            fig.add_trace(go.Scatter(y=lstm_output["y_true"], name="Actual", line=dict(color="blue")), row=1, col=1)
            fig.add_trace(go.Scatter(y=lstm_output["y_pred"], name="Predicted", line=dict(color="red", dash="dash")), row=1, col=1)
            fig.add_trace(go.Scatter(y=lstm_output["train_losses"], name="Train Loss"), row=1, col=2)
            fig.add_trace(go.Scatter(y=lstm_output["val_losses"], name="Val Loss"), row=1, col=2)
            fig.update_layout(height=400)
            st.plotly_chart(fig, width="stretch")

    with tab3:
        st.subheader("Model Comparison")
        comparison_data = []

        if "classical_output" in st.session_state:
            for name, results in st.session_state["classical_output"]["results"].items():
                comparison_data.append(results)
        if "lstm_output" in st.session_state:
            comparison_data.append(st.session_state["lstm_output"]["results"])

        if comparison_data:
            comp_df = pd.DataFrame(comparison_data).set_index("model")
            st.dataframe(comp_df)

            fig = px.bar(comp_df.reset_index(), x="model", y=["R2", "RMSE", "MAE"], barmode="group", title="Model Performance Comparison")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Train models to see comparison.")


elif page == "Prediction":
    st.header("Gold Price Prediction")

    if not os.path.exists("gold_data_features.csv"):
        st.warning("Please complete all previous steps first.")
        st.stop()

    df_features = pd.read_csv("gold_data_features.csv")
    current_price = df_features["Gold_Close"].iloc[-1]

    st.metric("Current Gold Price", f"${current_price:,.2f}")

    sentiment_impact = 0.0
    analyzed_news = []
    if os.path.exists("analyzed_news.pkl"):
        with open("analyzed_news.pkl", "rb") as f:
            analyzed_news = pickle.load(f)
        sentiment_impact = compute_sentiment_impact(analyzed_news)
        st.metric("Sentiment Impact", f"{sentiment_impact*100:+.3f}%")

    ml_predicted_price = current_price * (1 + sentiment_impact)

    best_model_name = "Statistical"
    if "classical_output" in st.session_state:
        output = st.session_state["classical_output"]
        best_model_name = output["best_model"]
        best_model = output["models"][best_model_name]
        last_features = df_features.iloc[-1:][output["feature_cols"]].values
        last_features_scaled = output["scaler"].transform(last_features)
        ml_predicted_price = best_model.predict(last_features_scaled)[0]
    elif "lstm_output" in st.session_state:
        lstm_out = st.session_state["lstm_output"]
        best_model_name = "LSTM"

    combined_change = ((ml_predicted_price - current_price) / current_price) * 100 + sentiment_impact * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price", f"${current_price:,.2f}")
    col2.metric("Predicted Price", f"${ml_predicted_price:,.2f}", delta=f"{combined_change:+.2f}%")
    col3.metric("Sentiment Impact", f"{sentiment_impact*100:+.3f}%")
    col4.metric("Best Model", best_model_name)

    fig = go.Figure()
    recent = df_features["Gold_Close"].tail(60)
    fig.add_trace(go.Scatter(x=list(range(len(recent))), y=recent.values, name="Historical", line=dict(color="gold")))
    fig.add_trace(go.Scatter(x=[len(recent)], y=[ml_predicted_price], name="Predicted", mode="markers", marker=dict(size=15, color="red", symbol="star")))
    fig.update_layout(title="Gold Price Prediction", xaxis_title="Days", yaxis_title="Price ($)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Prediction Explanation")
    explanation = generate_text_explanation(current_price, ml_predicted_price, combined_change, sentiment_impact, analyzed_news, best_model_name)
    st.markdown(explanation)


elif page == "News Analysis":
    st.header("News Sentiment Analysis")

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("Fetch & Analyze News"):
            with st.spinner("Fetching news..."):
                collector = NewsCollector()
                news = collector.fetch_gold_news()
                collector.save_news(news)

                analyzer = SentimentAnalyzer()
                analyzed = analyzer.analyze_batch(news)
                with open("analyzed_news.pkl", "wb") as f:
                    pickle.dump(analyzed, f)
                st.success(f"Analyzed {len(analyzed)} news items")
                st.rerun()

    if os.path.exists("analyzed_news.pkl"):
        with open("analyzed_news.pkl", "rb") as f:
            analyzed = pickle.load(f)

        analyzer = SentimentAnalyzer()
        stats = analyzer.get_summary_stats(analyzed)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total News", stats["total"])
        col2.metric("Positive", stats["positive"])
        col3.metric("Negative", stats["negative"])
        col4.metric("Avg Score", f"{stats['avg_score']:.3f}")

        fig = px.pie(values=[stats["positive"], stats["negative"], stats["neutral"]], names=["Positive", "Negative", "Neutral"], title="Sentiment Distribution")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Analyzed News")
        for item in analyzed:
            analysis = item.get("analysis", {})
            sentiment = analysis.get("sentiment", "neutral")
            score = analysis.get("score", 0)

            with st.expander(f"[{sentiment.upper()}] {item['title'][:100]}..."):
                st.write(f"**Score:** {score:+.2f}")
                st.write(f"**Impact:** {analysis.get('impact', 'N/A')}")
                st.write(f"**Reason:** {analysis.get('reason', 'N/A')}")
                st.write(f"**Source:** {item.get('source', 'N/A')}")
                st.write(f"**Date:** {item.get('date', 'N/A')}")
    else:
        st.info("Click 'Fetch & Analyze News' to start.")


st.divider()
st.caption("Gold Price Prediction System | ML + LSTM + Sentiment Analysis")
