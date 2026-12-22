import streamlit as st
import yfinance as yf
import pandas as pd
import requests
from google import genai

# 1. Page Setup
st.set_page_config(page_title="Chain Brain - All-in-One Forex AI", page_icon="🧠", layout="wide")
st.title("🧠 Chain Brain: Technical + News Sentiment AI")
st.caption("Pinagsamang Chart Indicators (EMA & RSI) at Live Forex News Analysis.")

# 2. Sidebar Settings
with st.sidebar:
    st.header("⚙️ Chain Brain Settings")
    finnhub_key = st.text_input("Finnhub API Key", type="password", help="Para sa live Forex news")
    gemini_key = st.text_input("Gemini API Key", type="password", help="Para sa AI analysis")
    
    pair_map = {
        "EUR/USD": {"ticker": "EURUSD=X", "currency": "EUR at USD"},
        "USD/JPY": {"ticker": "JPY=X", "currency": "USD at JPY"},
        "GBP/USD": {"ticker": "GBPUSD=X", "currency": "GBP at USD"},
        "XAU/USD (Gold)": {"ticker": "GC=F", "currency": "Gold (XAU) at USD"}
    }
    selected_pair = st.selectbox("Piliin ang Asset / Pair:", list(pair_map.keys()))
    timeframe = st.selectbox("Chart Timeframe:", ["15m", "1h", "4h", "1d"], index=1)
    
    st.divider()
    st.warning("⚠️ **Disclaimer:** Ang app na ito ay analytical at educational tool lamang. Hindi ito financial advice.")

# 3. Function para sa Technical Data (Yahoo Finance)
def get_technical_data(ticker, interval):
    period = "5d" if interval in ["15m", "1h"] else "1mo"
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    return df.dropna()

# 4. Function para sa Live Forex News (Finnhub)
def get_forex_news(api_key):
    url = f"https://finnhub.io{api_key}"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()[:5]
    return []

# 5. Main Execution Button
if st.button("🚀 Patakbuhin ang Full Market Analysis", type="primary"):
    if not finnhub_key or not gemini_key:
        st.error("Paki-lagay muna ang iyong Finnhub at Gemini API Keys sa kaliwang sidebar.")
    else:
        pair_info = pair_map[selected_pair]
        
        with st.spinner(f"Sinusuri ng Chain Brain ang charts at balita para sa {selected_pair}..."):
            df = get_technical_data(pair_info["ticker"], timeframe)
            news_list = get_forex_news(finnhub_key)
            
            if df is None or df.empty:
                st.error("Walang nakuha na price data. Subukan ang ibang timeframe.")
            else:
                latest = df.iloc[-1]
                price = round(float(latest['Close']), 4)
                rsi = round(float(latest['RSI']), 2)
                ema20 = round(float(latest['EMA_20']), 4)
                ema50 = round(float(latest['EMA_50']), 4)
                
                # Pagsama-samahin ang headlines para ipasa sa AI
                headlines_text = "\n".join([f"- {n.get('headline', '')}: {n.get('summary', '')}" for n in news_list]) if news_list else "Walang bagong balita."
                
                # Gemini Combined Analysis
                client = genai.Client(api_key=gemini_key)
                prompt = f"""
                Ikaw ang Chain Brain, isang master Forex analyst na pinagsasama ang Technical Analysis at Fundamental News Sentiment.
                Suriin ang {selected_pair} ({timeframe} timeframe) gamit ang datos na ito:

                [TECHNICAL DATA]
                - Current Price: {price}
                - RSI (14): {rsi} (>70 Overbought, <30 Oversold)
                - EMA 20: {ema20}
                - EMA 50: {ema50}

                [RECENT FOREX NEWS]
                {headlines_text}

                Ibigay ang pinagsamang hatol sa Taglish gamit ang eksaktong format na ito:
                ### 🎯 Combined Market Verdict: [STRONG BULLISH / BULLISH / NEUTRAL / BEARISH / STRONG BEARISH]
                - **Technical Alignment:** [Ano ang sinasabi ng EMA at RSI?]
                - **News Sentiment Alignment:** [Ano ang epekto ng mga balita sa {pair_info['currency']}?]
                - **Confluence Check:** [Magkasundo ba ang chart at balita, o magkasalungat? Ipaliwanag sa 2-3 pangungusap.]
                """
                
                ai_verdict = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                ).text

                # --- DISPLAY SECTION ---
                # Top: Combined AI Verdict
                st.info(ai_verdict)
                
                # Middle: Key Metrics
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Current Price", f"{price}")
                col2.metric("RSI (14)", f"{rsi}", "Overbought" if rsi > 70 else ("Oversold" if rsi < 30 else "Neutral"))
                col3.metric("EMA 20", f"{ema20}")
                col4.metric("EMA 50", f"{ema50}")
                
                st.divider()
                
                # Bottom: 2 Columns (Left = Charts, Right = News Feed)
                left_col, right_col = st.columns([1.3, 1])
                
                with left_col:
                    st.subheader(f"📈 Price & EMA Chart ({timeframe})")
                    st.line_chart(df[['Close', 'EMA_20', 'EMA_50']].tail(60))
                    st.subheader("📊 RSI (14) Momentum")
                    st.line_chart(df[['RSI']].tail(60))
                    
                with right_col:
                    st.subheader("📰 Pinakabagong Forex News")
                    if not news_list:
                        st.write("Walang nakuha na balita.")
                    for item in news_list:
                        with st.container(border=True):
                            st.markdown(f"**{item.get('headline', 'No Title')}**")
                            st.caption(f"Source: {item.get('source', 'Unknown')}")
                            st.markdown(f"[Basahin ang buong artikulo]({item.get('url', '#')})")
