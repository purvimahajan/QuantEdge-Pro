"""
╔══════════════════════════════════════════════════════════════════════════╗
║                                                                          ║
║   ██████╗ ██╗   ██╗ █████╗ ███╗   ██╗████████╗    ███████╗██████╗  ██████╗ ███████╗
║  ██╔═══██╗██║   ██║██╔══██╗████╗  ██║╚══██╔══╝    ██╔════╝██╔══██╗██╔════╝ ██╔════╝
║  ██║   ██║██║   ██║███████║██╔██╗ ██║   ██║       █████╗  ██║  ██║██║  ███╗█████╗
║  ██║▄▄ ██║██║   ██║██╔══██║██║╚██╗██║   ██║       ██╔══╝  ██║  ██║██║   ██║██╔══╝
║  ╚██████╔╝╚██████╔╝██║  ██║██║ ╚████║   ██║       ███████╗██████╔╝╚██████╔╝███████╗
║   ╚══▀▀═╝  ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═══╝   ╚═╝       ╚══════╝╚═════╝  ╚═════╝ ╚══════╝
║                                                                          ║
║              QUANT EDGE — Institutional Derivatives Analytics           ║
║              Multi-Source Real-Time · Advanced Pricing · Risk           ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import warnings
warnings.filterwarnings("ignore")

import io, json, math, sqlite3, time, re, html
from datetime import datetime, timedelta, date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf
from scipy.optimize import brentq, minimize
from scipy.stats import norm
from scipy.integrate import quad
from qe_market import currency_from_metadata, dividend_reference, inr_rate_reference, finite_number

try:
    from arch import arch_model
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# =============================================================================
# CONFIGURATION
# =============================================================================

DB_PATH = Path("quant_edge.db")

CURRENCY_SYMBOLS = {
    "USD":"$","INR":"₹","GBP":"£","EUR":"€","JPY":"¥",
    "HKD":"HK$","CAD":"C$","AUD":"A$","CNY":"¥","SGD":"S$",
    "CHF":"CHF ","KRW":"₩",
}

# Restrained, theme-compatible analytical chart palette.
PALETTE = {
    "primary": "#0D9488", "secondary": "#64748b", "success": "#16A34A",
    "warning": "#D97706", "danger": "#DC2626", "accent": "#2563EB",
    "muted": "#94A3B8", "bg": "#0F172A", "surface": "#F8FAFC", "border": "#E2E8F0",
}
PLOTLY_TEMPLATE = "plotly_white"

POPULAR_TICKERS = [
    ("RELIANCE.NS", "Reliance Industries (RELIANCE.NS) — NSE"),
    ("INFY.NS",     "Infosys Ltd (INFY.NS) — NSE"),
    ("TCS.NS",      "Tata Consultancy Services (TCS.NS) — NSE"),
    ("HDFCBANK.NS", "HDFC Bank (HDFCBANK.NS) — NSE"),
    ("ICICIBANK.NS","ICICI Bank (ICICIBANK.NS) — NSE"),
    ("^NSEI",       "Nifty 50 Index (^NSEI) — NSE"),
    ("^NSEBANK",    "Bank Nifty (^NSEBANK) — NSE"),
    ("AAPL",        "Apple Inc. (AAPL) — NASDAQ"),
    ("MSFT",        "Microsoft Corp. (MSFT) — NASDAQ"),
    ("TSLA",        "Tesla Inc. (TSLA) — NASDAQ"),
    ("NVDA",        "NVIDIA Corp. (NVDA) — NASDAQ"),
    ("SPY",         "SPDR S&P 500 ETF (SPY)"),
    ("QQQ",         "Invesco QQQ (QQQ)"),
    ("GC=F",        "Gold Futures (GC=F)"),
    ("BTC-USD",     "Bitcoin USD (BTC-USD)"),
]

INDIAN_COMPANIES = {
    "reliance":"RELIANCE.NS","tcs":"TCS.NS","infosys":"INFY.NS",
    "infy":"INFY.NS","hdfc":"HDFCBANK.NS","hdfc bank":"HDFCBANK.NS",
    "icici":"ICICIBANK.NS","icici bank":"ICICIBANK.NS",
    "sbi":"SBIN.NS","sbin":"SBIN.NS","state bank":"SBIN.NS",
    "wipro":"WIPRO.NS","itc":"ITC.NS","tata motors":"TATAMOTORS.NS",
    "tata steel":"TATASTEEL.NS","hindustan unilever":"HINDUNILVR.NS",
    "hul":"HINDUNILVR.NS","bharti airtel":"BHARTIARTL.NS",
    "airtel":"BHARTIARTL.NS","asian paints":"ASIANPAINT.NS",
    "maruti":"MARUTI.NS","maruti suzuki":"MARUTI.NS",
    "bajaj finance":"BAJFINANCE.NS","bajaj auto":"BAJAJ-AUTO.NS",
    "adani":"ADANIENT.NS","adani enterprises":"ADANIENT.NS",
    "adani ports":"ADANIPORTS.NS","adani green":"ADANIGREEN.NS",
    "nifty":"^NSEI","nifty50":"^NSEI","nifty 50":"^NSEI",
    "bank nifty":"^NSEBANK","banknifty":"^NSEBANK",
    "sensex":"^BSESN","axis bank":"AXISBANK.NS","axis":"AXISBANK.NS",
    "kotak":"KOTAKBANK.NS","larsen":"LT.NS","l&t":"LT.NS",
    "ongc":"ONGC.NS","coal india":"COALINDIA.NS","ntpc":"NTPC.NS",
    "power grid":"POWERGRID.NS","hcl":"HCLTECH.NS","hcl tech":"HCLTECH.NS",
    "tech mahindra":"TECHM.NS","sun pharma":"SUNPHARMA.NS",
    "dr reddy":"DRREDDY.NS","cipla":"CIPLA.NS","divis":"DIVISLAB.NS",
    "titan":"TITAN.NS","nestle":"NESTLEIND.NS","britannia":"BRITANNIA.NS",
    "zomato":"ZOMATO.NS","paytm":"PAYTM.NS","nykaa":"NYKAA.NS",
    "ioc":"IOC.NS","indian oil":"IOC.NS","bpcl":"BPCL.NS",
}

US_COMPANIES = {
    "apple":"AAPL","microsoft":"MSFT","google":"GOOGL","alphabet":"GOOGL",
    "amazon":"AMZN","tesla":"TSLA","meta":"META","facebook":"META",
    "netflix":"NFLX","nvidia":"NVDA","amd":"AMD","intel":"INTC",
    "s&p 500":"^GSPC","sp500":"^GSPC","nasdaq":"^IXIC","dow":"^DJI",
    "spy":"SPY","qqq":"QQQ","gold":"GC=F","oil":"CL=F",
    "bitcoin":"BTC-USD","ethereum":"ETH-USD",
    "berkshire":"BRK-B","jpmorgan":"JPM","visa":"V","walmart":"WMT",
}

NSE_FO_TICKERS = {
    "RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK","SBIN","AXISBANK",
    "KOTAKBANK","BHARTIARTL","ITC","HINDUNILVR","LT","BAJFINANCE",
    "ASIANPAINT","MARUTI","WIPRO","HCLTECH","TECHM","SUNPHARMA",
    "TATAMOTORS","TATASTEEL","POWERGRID","NTPC","ONGC","COALINDIA",
    "ADANIENT","ADANIPORTS","BAJAJFINSV","BRITANNIA","CIPLA",
    "DIVISLAB","DRREDDY","EICHERMOT","GRASIM","HDFCLIFE","HEROMOTOCO",
    "HINDALCO","INDUSINDBK","JSWSTEEL","M&M","NESTLEIND","SBILIFE",
    "TATACONSUM","TITAN","ULTRACEMCO","UPL","VEDL","BPCL","IOC",
}

# =============================================================================
# DATABASE
# =============================================================================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, ticker TEXT, spot REAL, iv REAL,
        hist_vol REAL, ewma_vol REAL, garch_vol REAL,
        rate REAL, div_yield REAL,
        options_verdict TEXT, futures_verdict TEXT,
        data_source TEXT
    )""")
    conn.commit()
    conn.close()

def save_snapshot(ticker, spot, iv, h_vol, e_vol, g_vol,
                   rate, div_yield, opt_v, fut_v, source):
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""INSERT INTO snapshots
            (ts,ticker,spot,iv,hist_vol,ewma_vol,garch_vol,
             rate,div_yield,options_verdict,futures_verdict,data_source)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now().isoformat(), ticker, spot, iv,
             h_vol, e_vol, g_vol, rate, div_yield, opt_v, fut_v, source))
        conn.commit()
        conn.close()
    except Exception:
        pass

init_db()

# =============================================================================
# SEARCH
# =============================================================================

@st.cache_data(ttl=900, show_spinner=False)
def search_ticker_live(query, max_results=12):
    query = query.strip()
    if not query:
        return POPULAR_TICKERS

    results, seen = [], set()
    key, key_upper = query.lower(), query.upper()

    def add(sym, label, score):
        if sym not in seen:
            results.append((sym, label, score))
            seen.add(sym)

    # Exact Indian match — highest priority
    for name, sym in INDIAN_COMPANIES.items():
        if key == name:
            add(sym, f"⭐ {name.title()} ({sym}) — NSE India", 100)

    # Exact US match
    for name, sym in US_COMPANIES.items():
        if key == name:
            add(sym, f"⭐ {name.title()} ({sym})", 95)

    # NSE F&O exact ticker
    if key_upper in NSE_FO_TICKERS:
        add(f"{key_upper}.NS", f"⭐ {key_upper} ({key_upper}.NS) — NSE F&O", 90)

    # Indian substring
    for name, sym in INDIAN_COMPANIES.items():
        if key in name and key != name:
            add(sym, f"🇮🇳 {name.title()} ({sym}) — NSE", 80)

    # NSE F&O prefix
    for fo_sym in NSE_FO_TICKERS:
        if fo_sym.startswith(key_upper) and fo_sym != key_upper:
            add(f"{fo_sym}.NS", f"🇮🇳 {fo_sym} ({fo_sym}.NS) — NSE F&O", 70)

    # US substring
    for name, sym in US_COMPANIES.items():
        if key in name and key != name:
            add(sym, f"🇺🇸 {name.title()} ({sym})", 60)

    has_strong_indian = any(s >= 80 for _, _, s in results)

    # Explicitly typed exchange symbols must remain selectable, even when a
    # search provider returns only fuzzy matches.
    if re.fullmatch(r"[A-Za-z0-9^][A-Za-z0-9.=_^-]{0,22}", query):
        clean = query.upper()
        if clean not in seen:
            add(clean, f"{clean} (exact ticker)", 110 if clean == query or any(c in clean for c in ".=^-") else 35)

    # Yahoo search — filtered when strong local match exists
    try:
        resp = requests.get(
            "https://query2.finance.yahoo.com/v1/finance/search",
            params={"q": query, "quotesCount": max_results,
                    "newsCount": 0, "enableFuzzyQuery": True},
            headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
        if resp.status_code == 200:
            for q in resp.json().get("quotes", []):
                sym = q.get("symbol", "")
                name = q.get("shortname") or q.get("longname") or sym
                exch = q.get("exchDisp", "")
                if not sym or sym in seen:
                    continue
                is_indian = sym.endswith(".NS") or sym.endswith(".BO")
                if has_strong_indian and not is_indian:
                    continue
                flag = ("🇮🇳" if is_indian
                         else "🇺🇸" if exch in ["NASDAQ","NYSE","NYSEArca"]
                         else "🌐")
                score = 65 if is_indian else 40
                add(sym, f"{flag} {name} ({sym}) — {exch}", score)
    except Exception:
        pass

    for sym, label in POPULAR_TICKERS:
        if sym.upper().startswith(key_upper) and sym not in seen:
            add(sym, label, 30)

    if not results:
        add(query.upper().replace(" ", ""),
             f"{query.upper()} (as-is)", 10)

    results.sort(key=lambda x: -x[2])
    return [(s, l) for s, l, _ in results[:max_results]]

# =============================================================================
# DATA — SPOT & HISTORY
# =============================================================================

def _rt_spot_yfinance(ticker):
    try:
        fi = yf.Ticker(ticker).fast_info
        p = getattr(fi, "last_price", None) or getattr(fi, "regular_market_price", None)
        if p and p > 0:
            return float(p), "Yahoo Finance (latest available quote)"
    except Exception:
        pass
    return None, None

def _rt_spot_nse(ticker):
    if not ticker.endswith(".NS"):
        return None, None
    try:
        symbol = ticker.replace(".NS", "")
        s = requests.Session()
        h = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
             "Accept": "application/json",
             "Referer": "https://www.nseindia.com/"}
        s.get("https://www.nseindia.com/", headers=h, timeout=5)
        r = s.get(f"https://www.nseindia.com/api/quote-equity?symbol={symbol}",
                    headers=h, timeout=5)
        if r.status_code == 200:
            p = r.json().get("priceInfo", {}).get("lastPrice")
            if p:
                return float(p), "NSE India (latest available quote)"
    except Exception:
        pass
    return None, None

def _rt_spot_stooq(ticker):
    """Stooq — free, no key, decent global coverage."""
    try:
        clean = ticker.lower().replace("^","").replace("=f",".f")
        # Convert to Stooq format
        if clean.endswith(".ns"):
            clean = clean.replace(".ns", ".in")
        elif not any(clean.endswith(x) for x in [".in",".uk",".de",".jp",".f"]):
            clean = clean + ".us"
        url = f"https://stooq.com/q/l/?s={clean}&f=sd2t2ohlcv&h&e=csv"
        r = requests.get(url, timeout=5)
        if r.status_code == 200 and len(r.text) > 20:
            lines = r.text.strip().split("\n")
            if len(lines) >= 2:
                cols = lines[1].split(",")
                if len(cols) >= 7 and cols[6] not in ("N/D",""):
                    return float(cols[6]), "Stooq (latest available close)"
    except Exception:
        pass
    return None, None

def get_realtime_spot(ticker, polygon_key="", av_key="", td_key=""):
    if ticker.endswith(".NS"):
        p, s = _rt_spot_nse(ticker)
        if p: return p, s
    p, s = _rt_spot_yfinance(ticker)
    if p: return p, s
    p, s = _rt_spot_stooq(ticker)
    if p: return p, s
    return None, None

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_yf_history(ticker, period="5y"):
    try:
        h = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if h.empty:
            return None, None, None
        h = h.copy()
        h["log_return"] = np.log(h["Close"] / h["Close"].shift(1))
        return float(h["Close"].iloc[-1]), h, "Yahoo Finance"
    except Exception:
        return None, None, None

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_stooq_history(ticker):
    """Stooq CSV history — public, no key, up to 10+ years."""
    try:
        clean = ticker.lower().replace("^","").replace("=f",".f")
        if clean.endswith(".ns"):
            clean = clean.replace(".ns", ".in")
        elif not any(clean.endswith(x) for x in [".in",".uk",".de",".jp",".f"]):
            clean = clean + ".us"
        url = f"https://stooq.com/q/d/l/?s={clean}&i=d"
        r = requests.get(url, timeout=10)
        if r.status_code == 200 and "Date" in r.text[:20]:
            df = pd.read_csv(io.StringIO(r.text))
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date").sort_index()
            df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
            return float(df["Close"].iloc[-1]), df, "Stooq"
    except Exception:
        pass
    return None, None, None

def get_spot_and_history(ticker, av_key="", td_key=""):
    """Try Yahoo → Stooq → Yahoo max period as fallbacks."""
    spot, hist, src = _fetch_yf_history(ticker, period="5y")
    if hist is not None and len(hist) >= 300:
        return spot, hist, src
    # Try Stooq
    spot2, hist2, src2 = _fetch_stooq_history(ticker)
    if hist2 is not None and (hist is None or len(hist2) > len(hist)):
        return spot2, hist2, src2
    # Last resort: Yahoo max
    if hist is None:
        spot3, hist3, src3 = _fetch_yf_history(ticker, period="max")
        if hist3 is not None:
            return spot3, hist3, src3
    return spot, hist, src

@st.cache_data(ttl=3600, show_spinner=False)
def get_security_metadata(ticker):
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    if not info.get("currency"):
        try:
            code = yf.Ticker(ticker).fast_info.currency
            if code:
                info["currency"] = code
        except Exception:
            pass
    return {"currency": currency_from_metadata(ticker,info),
            "exchange": info.get("exchange") or ("NSE" if ticker.endswith(".NS") else "BSE" if ticker.endswith(".BO") else None),
            "sector": info.get("sector"), "name": info.get("shortName"),
            "dividend_info": {k: info.get(k) for k in ("trailingAnnualDividendRate","dividendYield")}}

@st.cache_data(ttl=3600, show_spinner=False)
def get_benchmark(currency):
    # Quote currencies, not a company's reporting currency, determine the benchmark.
    if currency=="INR":
        return inr_rate_reference()
    if currency=="USD":
        try:
            irx=yf.Ticker("^IRX").history(period="1mo")
            series=irx["Close"].dropna()
            if not series.empty:
                r=float(series.iloc[-1])/100
                obs=pd.Timestamp(series.index[-1]).date()
                if -.05 < r < .30 and 0 <= (date.today()-obs).days <= 45:
                    return {"rate":r,"currency":"USD","date":obs.isoformat(),
                            "source":"Yahoo Finance ^IRX, US 13-week Treasury-bill yield proxy",
                            "url":"https://finance.yahoo.com/quote/%5EIRX/"}
        except Exception:
            pass
    return {"rate":None,"currency":currency,"date":None,
            "source":f"No verified {currency} short-term government benchmark; manual input required",
            "url":None}

# =============================================================================
# OPTIONS
# =============================================================================

def _standardise_chain(df):
    df=df.copy()
    df["strike"]=pd.to_numeric(df.get("strike"),errors="coerce")
    df=df[df["strike"].notna() & (df["strike"]>0)]
    for c in ["bid","ask","lastPrice","openInterest","volume"]:
        if c not in df.columns:
            df[c]=np.nan
        df[c]=pd.to_numeric(df[c],errors="coerce")
    ba=(df["bid"]>0)&(df["ask"]>0)&(df["ask"]>=df["bid"])
    last=df["lastPrice"].where(df["lastPrice"]>0)
    df["mid_price"]=np.where(ba,(df["bid"]+df["ask"])/2,last)
    df["premium_basis"]=np.where(ba,"Bid/ask midpoint",np.where(last.notna(),"Last traded premium","Unavailable"))
    return df

def _get_nse_session():
    s = requests.Session()
    h = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/120.0.0.0 Safari/537.36",
         "Accept": "application/json",
         "Accept-Language": "en-US,en;q=0.9",
         "Referer": "https://www.nseindia.com/option-chain"}
    s.headers.update(h)
    try:
        s.get("https://www.nseindia.com/", timeout=6)
        time.sleep(0.3)
        s.get("https://www.nseindia.com/option-chain", timeout=6)
    except Exception:
        pass
    return s

def _nse_expiry(value):
    for fmt in ("%d-%b-%Y","%Y-%m-%d","%d-%b-%y"):
        try:
            return datetime.strptime(str(value),fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None

def _parse_nse_chain(data, symbol, requested_expiry=None):
    records=data.get("records",{}) if isinstance(data,dict) else {}
    raw=records.get("data",[])
    underlying=finite_number(records.get("underlyingValue"))
    rows=[]
    for item in raw:
        for key,ot in (("CE","call"),("PE","put")):
            side=item.get(key) or {}
            if not side: continue
            k=finite_number(side.get("strikePrice",item.get("strikePrice")))
            exp=_nse_expiry(side.get("expiryDate") or item.get("expiryDate") or requested_expiry)
            returned_symbol=side.get("underlying")
            if returned_symbol and str(returned_symbol).upper()!=symbol.upper(): continue
            if not exp or not k or k<=0 or exp<date.today().isoformat(): continue
            if requested_expiry and exp!=_nse_expiry(requested_expiry): continue
            if underlying is None:
                underlying=finite_number(side.get("underlyingValue"))
            def field(*names):
                for name in names:
                    val=finite_number(side.get(name))
                    if val is not None:return val
                return np.nan
            rows.append({"strike":k,"type":ot,"expiry":exp,
                         "lastPrice":field("lastPrice"),"bid":field("bidprice","bidPrice"),
                         "ask":field("askPrice","askprice"),"openInterest":field("openInterest"),
                         "volume":field("totalTradedVolume","volume"),
                         "impliedVolatility":field("impliedVolatility")/100})
    if not rows:return {},underlying
    df=_standardise_chain(pd.DataFrame(rows)).drop_duplicates(["expiry","strike","type"])
    return {e:g.copy() for e,g in df.groupby("expiry")},underlying

def _options_nse_live(ticker):
    if not (ticker.endswith(".NS") or ticker in ("^NSEI","^NSEBANK")):
        return [],{},None,None
    symbol={"^NSEI":"NIFTY","^NSEBANK":"BANKNIFTY"}.get(ticker,ticker.removesuffix(".NS"))
    is_idx=ticker.startswith("^")
    session=_get_nse_session()
    base="https://www.nseindia.com/api/"
    def retrieve(path,params):
        try:
            res=session.get(base+path,params=params,timeout=6)
            if res.status_code==200:
                return res.json()
        except (requests.RequestException,ValueError):
            pass
        return {}
    try:
        # Current public web endpoint: discover exchange-listed expiries first.
        info=retrieve("option-chain-contract-info",{"symbol":symbol})
        raw_exp=(info.get("expiryDates") or info.get("payload",{}).get("expiryDates")
                 or info.get("records",{}).get("expiryDates") or [])
        valid=sorted({(_nse_expiry(e),e) for e in raw_exp if _nse_expiry(e)
                      and _nse_expiry(e)>=date.today().isoformat()})
        chains={}; underlying=None
        # Limit requests, loading up to six listed expiries per retrieval.
        for _,e in valid[:6]:
            data=retrieve("option-chain-v3",{"type":"Indices" if is_idx else "Equity","symbol":symbol,"expiry":e})
            parsed,price=_parse_nse_chain(data,symbol,e)
            chains.update(parsed)
            if price is not None and price>0: underlying=price
        if chains:
            return sorted(chains),chains,"NSE India (v3 returned chain)",underlying
        # Legacy endpoint retained as a best-effort fallback, not a guarantee.
        data=retrieve("option-chain-indices" if is_idx else "option-chain-equities",{"symbol":symbol})
        chains,underlying=_parse_nse_chain(data,symbol)
        if chains:
            return sorted(chains),chains,"NSE India (legacy returned chain)",underlying
    except Exception:
        pass
    finally:
        session.close()
    return [],{},None,None

def _parse_yahoo_opt(item, opt_type):
    def gv(x, d=np.nan):
        if isinstance(x, dict):
            return x.get("raw", d)
        return x if x is not None else d
    try:
        return {
            "strike": gv(item.get("strike")),
            "lastPrice": gv(item.get("lastPrice")),
            "bid": gv(item.get("bid")),
            "ask": gv(item.get("ask")),
            "openInterest": gv(item.get("openInterest")),
            "volume": gv(item.get("volume")),
            "impliedVolatility": gv(item.get("impliedVolatility")),
            "type": opt_type,
        }
    except Exception:
        return None

def _options_yfinance_robust(ticker):
    chains = {}
    try:
        tk = yf.Ticker(ticker)
        exp_list = list(tk.options)
        if exp_list:
            for e in exp_list[:8]:
                try:
                    oc = tk.option_chain(e)
                    calls = oc.calls.copy(); puts = oc.puts.copy()
                    calls["type"], puts["type"] = "call", "put"
                    df = pd.concat([calls, puts], ignore_index=True)
                    df = _standardise_chain(df)
                    if len(df) > 0:
                        chains[e] = df
                except Exception:
                    continue
            if chains:
                return sorted(chains.keys()), chains, "Yahoo Finance"
    except Exception:
        pass
    try:
        url = f"https://query2.finance.yahoo.com/v7/finance/options/{ticker}"
        h = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=h, timeout=8)
        if r.status_code == 200:
            data = r.json()
            result = data.get("optionChain", {}).get("result", [])
            if result:
                item = result[0]
                for ob in item.get("options", []):
                    exp_ts = ob.get("expirationDate", 0)
                    exp = datetime.utcfromtimestamp(exp_ts).strftime("%Y-%m-%d")
                    rows = ([_parse_yahoo_opt(c,"call") for c in ob.get("calls",[])] +
                             [_parse_yahoo_opt(p,"put") for p in ob.get("puts",[])])
                    rows = [r for r in rows if r]
                    if rows:
                        chains[exp] = _standardise_chain(pd.DataFrame(rows))
                if chains:
                    return sorted(chains.keys()), chains, "Yahoo v7 API"
    except Exception:
        pass
    return [], {}, None

def _options_cboe_delayed(ticker):
    try:
        clean = ticker.upper().split(".")[0]
        url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{clean}.json"
        r = requests.get(url, timeout=8, headers={"User-Agent":"Mozilla/5.0"})
        if r.status_code != 200:
            return [], {}, None
        raw = r.json().get("data", [])
        if isinstance(raw,dict): raw=raw.get("options",[])
        if not raw:
            return [], {}, None
        rows = []
        for item in raw:
            opt = item.get("option", "")
            if not opt:
                continue
            try:
                m = re.search(r"(\d{6})([CP])(\d{8})$", opt.replace(" ",""))
                if not m:
                    continue
                exp_str = m.group(1); pc = m.group(2)
                strike = int(m.group(3)) / 1000
                exp = f"20{exp_str[:2]}-{exp_str[2:4]}-{exp_str[4:6]}"
                ot = "call" if pc == "C" else "put"
                bid = finite_number(item.get("bid"))
                ask = finite_number(item.get("ask"))
                last = finite_number(item.get("last"))
                rows.append({
                    "strike": strike, "type": ot, "expiry": exp,
                    "lastPrice": last, "bid": bid, "ask": ask,
                    "openInterest": finite_number(item.get("open_interest")),
                    "volume": finite_number(item.get("volume")),
                    "impliedVolatility": np.nan,
                })
            except Exception:
                continue
        if not rows:
            return [], {}, None
        df = _standardise_chain(pd.DataFrame(rows))
        exps = sorted(df["expiry"].dropna().unique().tolist())
        chains = {e: df[df["expiry"]==e].copy() for e in exps}
        return exps, chains, "CBOE Delayed"
    except Exception:
        return [], {}, None

def _synthetic_chain(spot, rate, div_yield, vol):
    days_list = [7, 14, 30, 60, 90, 180]
    pcts = np.array([0.60,0.70,0.80,0.85,0.90,0.925,0.95,0.975,
                       1.00,1.025,1.05,1.075,1.10,1.15,1.20,1.30,1.40])
    strikes = np.round(spot * pcts, 2)
    today = datetime.now()
    chains, expiries = {}, []
    for days in days_list:
        exp = (today + timedelta(days=days)).strftime("%Y-%m-%d")
        tau = days / 365
        rows = []
        for K in strikes:
            for ot in ["call","put"]:
                p = bsm_price(spot, float(K), rate, div_yield, vol, tau, ot)
                rows.append({
                    "strike": float(K), "type": ot, "expiry": exp,
                    "lastPrice": np.nan, "bid": np.nan,
                    "ask": np.nan, "mid_price": p,
                    "openInterest": np.nan, "volume": np.nan,
                    "impliedVolatility": vol, "synthetic": True, "premium_basis":"BSM scenario (not quote)",
                })
        chains[exp] = pd.DataFrame(rows)
        expiries.append(exp)
    return expiries, chains

def get_options_data(ticker, polygon_key=""):
    debug = []
    is_indian = ticker.endswith(".NS") or ticker in ["^NSEI","^NSEBANK"]
    is_us = not is_indian and bool(re.fullmatch(r"[A-Z][A-Z0-9-]{0,7}",ticker.upper()))

    if is_indian:
        debug.append("NSE India: trying expiry discovery + v3, then legacy endpoints")
        exp, chains, src, nse_spot = _options_nse_live(ticker)
        if exp:
            debug.append(f"   ✅ {src}: {len(exp)} expiries")
            return exp, chains, src, False, debug, nse_spot
        debug.append("NSE returned no usable chain (provider access, listed contract or response availability)")

    debug.append("🌐 Trying Yahoo Finance...")
    exp, chains, src = _options_yfinance_robust(ticker)
    if exp:
        debug.append(f"   ✅ {src}: {len(exp)} expiries")
        return exp, chains, src, False, debug, None
    debug.append("   ❌ Yahoo returned no data")

    if is_us:
        debug.append("🇺🇸 Trying CBOE Delayed...")
        exp, chains, src = _options_cboe_delayed(ticker.upper().split(".")[0])
        if exp:
            debug.append(f"   ✅ {src}: {len(exp)} expiries")
            return exp, chains, src, False, debug, None
        debug.append("   ❌ CBOE returned no data")

    debug.append("⚠️ Falling back to synthetic BSM chain")
    return None, None, "Synthetic (BSM)", True, debug, None

# =============================================================================
# PRICING
# =============================================================================

def bsm_d1d2(S, K, r, q, v, T):
    d1 = (np.log(S/K) + (r-q+0.5*v**2)*T) / (v*np.sqrt(T))
    return d1, d1 - v*np.sqrt(T)

def bsm_price(S, K, r, q, v, T, opt="call"):
    if T <= 0 or v <= 0:
        return max(0, S-K) if opt=="call" else max(0, K-S)
    d1, d2 = bsm_d1d2(S, K, r, q, v, T)
    if opt == "call":
        return S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*np.exp(-q*T)*norm.cdf(-d1)

def bsm_greeks(S, K, r, q, v, T, opt="call"):
    z = {k:0.0 for k in ["delta","gamma","vega","theta","rho","vanna","volga","charm"]}
    if T <= 0 or v <= 0:
        return z
    try:
        d1, d2 = bsm_d1d2(S, K, r, q, v, T)
        pdf = norm.pdf(d1)
        dq, dr, st_ = np.exp(-q*T), np.exp(-r*T), np.sqrt(T)
        gamma = dq*pdf / (S*v*st_)
        vega = S*dq*pdf*st_ / 100
        vanna = -dq*pdf*d2 / v
        volga = vega*d1*d2 / v
        charm = dq*pdf*(2*(r-q)*T - d2*v*st_) / (2*T*v*st_)
        if opt == "call":
            delta = dq*norm.cdf(d1)
            theta = (-S*dq*pdf*v/(2*st_) - r*K*dr*norm.cdf(d2) + q*S*dq*norm.cdf(d1))/365
            rho = K*T*dr*norm.cdf(d2) / 100
        else:
            delta = dq*(norm.cdf(d1)-1)
            theta = (-S*dq*pdf*v/(2*st_) + r*K*dr*norm.cdf(-d2) - q*S*dq*norm.cdf(-d1))/365
            rho = -K*T*dr*norm.cdf(-d2) / 100
            charm = -charm
        return {"delta":delta,"gamma":gamma,"vega":vega,"theta":theta,
                "rho":rho,"vanna":vanna,"volga":volga,"charm":charm}
    except Exception:
        return z

def binomial_price(S, K, r, q, v, T, opt="call", style="european", steps=200):
    if T <= 0 or v <= 0:
        return max(0, S-K) if opt=="call" else max(0, K-S)
    dt = T/steps; u = np.exp(v*np.sqrt(dt)); d = 1/u
    p = (np.exp((r-q)*dt)-d)/(u-d); disc = np.exp(-r*dt)
    j = np.arange(steps+1)
    prices = S*(u**(steps-j))*(d**j)
    vals = np.maximum(prices-K, 0) if opt=="call" else np.maximum(K-prices, 0)
    for i in range(steps-1, -1, -1):
        vals = disc*(p*vals[:-1] + (1-p)*vals[1:])
        if style == "american":
            ji = np.arange(i+1)
            pi = S*(u**(i-ji))*(d**ji)
            intr = np.maximum(pi-K, 0) if opt=="call" else np.maximum(K-pi, 0)
            vals = np.maximum(vals, intr)
    return float(vals[0])

def monte_carlo_price(S, K, r, q, v, T, opt="call", n_paths=50_000, seed=42):
    if T <= 0 or v <= 0:
        p = max(0, S-K) if opt=="call" else max(0, K-S)
        return p, 0.0
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    ST = S*np.exp((r-q-0.5*v**2)*T + v*np.sqrt(T)*z)
    pay = np.maximum(ST-K, 0) if opt=="call" else np.maximum(K-ST, 0)
    dp = np.exp(-r*T)*pay
    return float(dp.mean()), float(dp.std(ddof=1)/np.sqrt(n_paths))

def heston_char(phi, S, K, r, q, T, v0, k, th, sv, rh):
    xi = k - rh*sv*1j*phi
    d = np.sqrt(xi**2 + sv**2*(phi**2+1j*phi))
    g = (xi-d)/(xi+d); edt = np.exp(-d*T)
    C = (r-q)*1j*phi*T + k*th/sv**2 * ((xi-d)*T - 2*np.log((1-g*edt)/(1-g)))
    D = (xi-d)/sv**2 * (1-edt)/(1-g*edt)
    return np.exp(C + D*v0 + 1j*phi*np.log(S*np.exp((r-q)*T)))

def heston_price(S, K, r, q, T, v0, k, th, sv, rh, opt="call"):
    if T <= 0:
        return max(0, S-K) if opt=="call" else max(0, K-S)
    Kl = np.log(K)
    def I1(p):
        cf = heston_char(p-1j, S, K, r, q, T, v0, k, th, sv, rh)
        cf0 = heston_char(-1j, S, K, r, q, T, v0, k, th, sv, rh)
        return np.real(np.exp(-1j*p*Kl)*cf/(1j*p*cf0))
    def I2(p):
        cf = heston_char(p, S, K, r, q, T, v0, k, th, sv, rh)
        return np.real(np.exp(-1j*p*Kl)*cf/(1j*p))
    try:
        P1 = 0.5 + (1/math.pi)*quad(I1, 0, 200, limit=100)[0]
        P2 = 0.5 + (1/math.pi)*quad(I2, 0, 200, limit=100)[0]
        c = S*np.exp(-q*T)*P1 - K*np.exp(-r*T)*P2
        return max(0, c) if opt=="call" else max(0, c - S*np.exp(-q*T) + K*np.exp(-r*T))
    except Exception:
        return bsm_price(S, K, r, q, max(np.sqrt(v0),0.01), T, opt)

def calibrate_heston(S, r, q, T, ks, ivs, opt="call"):
    if len(ks) < 3:
        return {"v0":0.04,"kappa":2.0,"theta":0.04,"sigma_v":0.3,"rho":-0.7}
    def obj(p):
        v0,k,th,sv,rh = p
        if v0<=0 or k<=0 or th<=0 or sv<=0 or abs(rh)>=1:
            return 1e6
        errs = []
        for K, miv in zip(ks, ivs):
            hp = heston_price(S, K, r, q, T, v0, k, th, sv, rh, opt)
            biv = implied_vol(hp, S, K, r, q, T, opt)
            if not np.isnan(biv):
                errs.append((biv-miv)**2)
        return np.mean(errs) if errs else 1e6
    try:
        res = minimize(obj, [0.04,2.0,0.04,0.3,-0.7],
                       bounds=[(1e-4,1),(0.1,10),(1e-4,1),(0.01,1),(-0.99,0.99)],
                       method="L-BFGS-B", options={"maxiter":200})
        v0,k,th,sv,rh = res.x
        return {"v0":v0,"kappa":k,"theta":th,"sigma_v":sv,"rho":rh}
    except Exception:
        return {"v0":0.04,"kappa":2.0,"theta":0.04,"sigma_v":0.3,"rho":-0.7}

def merton_jump_price(S, K, r, q, v, T, lam=0.75, mu=0, sig=0.15, opt="call", n=40):
    if T <= 0:
        return max(0, S-K) if opt=="call" else max(0, K-S)
    lp = lam*np.exp(mu + 0.5*sig**2)
    price = 0.0
    for kk in range(n):
        w = (np.exp(-lp*T)*(lp*T)**kk) / math.factorial(kk)
        vk = np.sqrt(v**2 + kk*sig**2/max(T,1e-6))
        rk = r - lam*(np.exp(mu+0.5*sig**2)-1) + kk*(mu+0.5*sig**2)/max(T,1e-6)
        price += w*bsm_price(S, K, rk, q, vk, T, opt)
    return float(price)

def implied_vol(mp, S, K, r, q, T, opt="call"):
    if T <= 0 or pd.isna(mp) or mp <= 0:
        return np.nan
    intr = max(0, S-K) if opt=="call" else max(0, K-S)
    if mp < intr*0.99:
        return np.nan
    def obj(v):
        return bsm_price(S, K, r, q, v, T, opt) - mp
    try:
        return brentq(obj, 1e-4, 5.0, maxiter=200)
    except ValueError:
        return np.nan

def model_free_iv(chain, S, r, T):
    try:
        if chain.empty:
            return np.nan
        pc = "mid_price" if "mid_price" in chain.columns else "lastPrice"
        calls = chain[(chain["type"]=="call") & (chain["strike"]>S)].sort_values("strike")
        puts = chain[(chain["type"]=="put") & (chain["strike"]<S)].sort_values("strike")
        if len(calls) < 2 and len(puts) < 2:
            return np.nan
        ss = 0.0; F = S*np.exp(r*T)
        for df in [calls, puts]:
            if len(df) < 2:
                continue
            ks = df["strike"].values; qs = df[pc].values
            dks = np.diff(ks)
            for i in range(len(dks)):
                ss += 2*dks[i]/(ks[i+1]**2)*np.exp(r*T)*(qs[i]+qs[i+1])/2
        ss -= (F/S - 1)**2
        ss = max(0, ss)/T
        return float(np.sqrt(ss))
    except Exception:
        return np.nan

def build_vol_surface(chain_dict, S, r, q, opt="call"):
    rows = []
    for exp, chain in chain_dict.items():
        try:
            T = max((date.fromisoformat(exp)-date.today()).days,1)/365
        except Exception:
            continue
        if chain.empty: continue
        pc = "mid_price" if "mid_price" in chain.columns else "lastPrice"
        sub = chain[chain["type"]==opt].copy()
        if sub.empty: continue
        for _, row in sub.iterrows():
            K = float(row["strike"]); mp = row.get(pc, np.nan)
            oi = row.get("openInterest", 0)
            if pd.isna(mp) or mp <= 0: continue
            iv = implied_vol(mp, S, K, r, q, T, opt)
            if np.isnan(iv) or iv<0.01 or iv>3: continue
            rows.append({"expiry":exp,"strike":K,"moneyness":K/S,
                          "iv":iv,"tau":T,"oi":float(oi) if oi else 0.0})
    return pd.DataFrame(rows)

def calculate_pcr(chain):
    if chain.empty:
        return None, None
    calls, puts=chain[chain["type"]=="call"],chain[chain["type"]=="put"]
    def ratio(field):
        if field not in calls or field not in puts or calls.empty or puts.empty: return None
        c,p=pd.to_numeric(calls[field],errors="coerce"),pd.to_numeric(puts[field],errors="coerce")
        if c.isna().any() or p.isna().any() or c.sum()<=0:return None
        return float(p.sum()/c.sum())
    return ratio("openInterest"),ratio("volume")

# =============================================================================
# VOL ESTIMATION
# =============================================================================

def historical_vol(lr, window=252):
    r = lr.dropna().tail(window)
    return float(r.std()*np.sqrt(252)) if len(r) >= 10 else np.nan

def ewma_vol(lr, lam=0.94):
    r = lr.dropna().values
    if len(r) < 10:
        return np.nan
    var = r[0]**2
    for ret in r[1:]:
        var = lam*var + (1-lam)*ret**2
    return float(np.sqrt(var*252))

def garch_forecast_vol(lr, horizon=5):
    r = lr.dropna()*100
    if len(r) < 100 or not HAS_ARCH:
        return np.nan
    try:
        fit = arch_model(r, vol="Garch", p=1, q=1, dist="normal").fit(disp="off")
        fc = fit.forecast(horizon=horizon, reindex=False)
        vf = fc.variance.values[-1].mean()
        return float(np.sqrt(vf)/100*np.sqrt(252))
    except Exception:
        return np.nan

def xgboost_vol_forecast(lr, fd=5):
    if not HAS_XGB or len(lr.dropna()) < 120:
        return np.nan
    try:
        r = lr.dropna().copy()
        df = pd.DataFrame({"r": r})
        for lag in [1,2,3,5]:
            df[f"abs{lag}"] = df["r"].abs().shift(lag)
        for w in [5,10,21]:
            df[f"rv{w}"] = df["r"].rolling(w).std()*np.sqrt(252)
        df["target"] = df["r"].rolling(fd).std().shift(-fd)*np.sqrt(252)
        df = df.dropna()
        if len(df) < 60:
            return np.nan
        s = int(len(df)*0.8)
        X_tr, y_tr = df.iloc[:s,:-1].values, df.iloc[:s,-1].values
        X_te = df.iloc[-1:,:-1].values
        m = xgb.XGBRegressor(n_estimators=100, max_depth=3,
                              learning_rate=0.05, verbosity=0)
        m.fit(X_tr, y_tr)
        return max(float(m.predict(X_te)[0]), 0.01)
    except Exception:
        return np.nan

def realized_vol_series(lr, window=21):
    return lr.rolling(window).std()*np.sqrt(252)

# =============================================================================
# STRATEGIES
# =============================================================================

STRATEGIES = {
    "Long Call":       [("call",+1,1.00)],
    "Long Put":        [("put",+1,1.00)],
    "Short Call":      [("call",-1,1.00)],
    "Short Put":       [("put",-1,1.00)],
    "Long Straddle":   [("call",+1,1.00),("put",+1,1.00)],
    "Short Straddle":  [("call",-1,1.00),("put",-1,1.00)],
    "Long Strangle":   [("call",+1,1.05),("put",+1,0.95)],
    "Bull Call Spread":[("call",+1,1.00),("call",-1,1.05)],
    "Bear Put Spread": [("put",+1,1.00),("put",-1,0.95)],
    "Iron Condor":     [("put",-1,0.90),("put",+1,0.95),
                        ("call",+1,1.05),("call",-1,1.10)],
    "Butterfly":       [("call",+1,0.95),("call",-2,1.00),("call",+1,1.05)],
}

def strategy_payoff(strat, S, r, q, v, T):
    legs = STRATEGIES.get(strat, [])
    sr = np.linspace(S*0.5, S*1.5, 300)
    net_pay = np.zeros(300); net_prem = 0.0; info = []
    for (ot, qty, mm) in legs:
        K = S*mm
        pr = bsm_price(S, K, r, q, v, T, ot)
        net_prem += qty*pr
        pay = np.maximum(sr-K, 0) if ot=="call" else np.maximum(K-sr, 0)
        net_pay += qty*pay
        info.append({"type":ot,"qty":qty,"strike":round(K,2),"premium":round(pr,4)})
    pnl = net_pay + net_prem
    bes = []
    for i in range(len(pnl)-1):
        if pnl[i]*pnl[i+1] < 0:
            be = sr[i] + (0-pnl[i])/(pnl[i+1]-pnl[i])*(sr[i+1]-sr[i])
            bes.append(round(float(be), 2))
    return sr, pnl, net_prem, info, bes, float(pnl.max()), float(pnl.min())

# =============================================================================
# RISK
# =============================================================================

def calculate_var_cvar(lr, conf=0.95, days=1, pv=100_000):
    r = lr.dropna()
    if len(r) < 30:
        return {}
    sr = r*np.sqrt(days)
    mu, sig = sr.mean(), sr.std()
    z = norm.ppf(1-conf)
    pvar = -(mu+z*sig)*pv
    pcvar = -(mu-sig*norm.pdf(z)/(1-conf))*pv
    hvar = -np.percentile(sr, (1-conf)*100)*pv
    mask = sr <= (-hvar/pv)
    hcvar = -sr[mask].mean()*pv if mask.any() else hvar
    return {"param_var":pvar,"param_cvar":pcvar,"hist_var":hvar,"hist_cvar":hcvar}

def stress_test(S, K, r, q, v, T, gr, opt, qty=1):
    base = bsm_price(S, K, r, q, v, T, opt)
    sh = {
        "Spot −20%":{"dS":-0.20*S,"dV":0,"dR":0},
        "Spot −10%":{"dS":-0.10*S,"dV":0,"dR":0},
        "Spot −5%": {"dS":-0.05*S,"dV":0,"dR":0},
        "Spot +5%": {"dS":+0.05*S,"dV":0,"dR":0},
        "Spot +10%":{"dS":+0.10*S,"dV":0,"dR":0},
        "Spot +20%":{"dS":+0.20*S,"dV":0,"dR":0},
        "Vol +25%": {"dS":0,"dV":+0.25*v,"dR":0},
        "Vol +50%": {"dS":0,"dV":+0.50*v,"dR":0},
        "Vol −25%": {"dS":0,"dV":-0.25*v,"dR":0},
        "Rate +100bp":{"dS":0,"dV":0,"dR":+0.01},
        "Rate −100bp":{"dS":0,"dV":0,"dR":-0.01},
        "Crash":    {"dS":-0.20*S,"dV":+0.50*v,"dR":-0.005},
    }
    out = {}
    for n, s in sh.items():
        exact = (bsm_price(S+s["dS"], K, r+s["dR"], q, v+s["dV"], T, opt) - base)*qty
        approx = (gr["delta"]*s["dS"] + 0.5*gr["gamma"]*s["dS"]**2
                   + gr["vega"]*100*(s["dV"]/0.01)*0.01
                   + gr["rho"]*100*(s["dR"]/0.01)*0.01)*qty
        out[n] = {"approx_pnl":approx, "exact_pnl":exact}
    return out

# =============================================================================
# HEDGING & FUTURES
# =============================================================================

def simulate_gbm_path(S, r, q, v, T, n=60, seed=None):
    rng = np.random.default_rng(seed)
    dt = T/n; z = rng.standard_normal(n)
    lr = (r-q-0.5*v**2)*dt + v*np.sqrt(dt)*z
    return S*np.exp(np.concatenate([[0], np.cumsum(lr)]))

def simulate_delta_hedge(path, K, r, q, v, T, opt="call", rehedge=1, cost_bps=5):
    n = len(path); dt = T/(n-1)
    cash = bsm_price(path[0], K, r, q, v, T, opt)
    prev_d, shares, rows = 0.0, 0.0, []
    for i in range(n):
        trem = max(T-i*dt, 1e-6); s = path[i]
        delta = bsm_greeks(s, K, r, q, v, trem, opt)["delta"]
        if i % rehedge == 0 or i == n-1:
            trade = delta - prev_d
            cash -= trade*s + abs(trade)*s*(cost_bps/10_000)
            shares += trade; prev_d = delta
        cash *= np.exp(r*dt)
        rows.append({"step":i,"spot":s,"delta":delta,"cash":cash})
    payoff = max(path[-1]-K, 0) if opt=="call" else max(K-path[-1], 0)
    return pd.DataFrame(rows), cash + shares*path[-1] - payoff

def theoretical_forward_price(S, r, q, T):
    return S*np.exp((r-q)*T)

# =============================================================================
# BACKTEST
# =============================================================================

def walk_forward_backtest(hist, vol_threshold=0.15, n_windows=5, min_days=100):
    r = hist["log_return"].dropna()
    total = len(r)
    if total < min_days:
        return pd.DataFrame(), f"Need ≥{min_days} days, got {total}"
    if total >= 504: lw, nw = 252, min(n_windows, 5)
    elif total >= 252: lw, nw = 126, min(n_windows, 4)
    elif total >= 150: lw, nw = 63, min(n_windows, 3)
    else: lw, nw = 42, min(n_windows, 3)
    step = max((total - lw)//(nw+1), 20)
    results = []
    for w in range(nw):
        te = lw + w*step; ts = te; tend = min(ts+step, total)
        if tend - ts < 5: continue
        tr = r.iloc[:te]; testr = r.iloc[ts:tend]
        ev = ewma_vol(tr); hv = historical_vol(tr, window=min(252, len(tr)))
        sig = ("sell" if not np.isnan(ev) and not np.isnan(hv)
                and ev > hv*(1+vol_threshold) else "hold")
        rv = float(testr.std()*np.sqrt(252)) if len(testr) > 5 else np.nan
        pnl = (ev-rv) if sig == "sell" and not np.isnan(rv) else 0.0
        results.append({"window":w+1,"train_days":te,"ewma_vol":ev,
                          "hist_vol":hv,"signal":sig,"realized_vol":rv,
                          "approx_pnl":pnl})
    df = pd.DataFrame(results)
    return df, f"Adaptive: {total} days → {lw}d train × {nw} windows"

def performance_stats(pnl):
    r = pnl.dropna()
    if len(r) < 2:
        return {}
    mu = r.mean(); sd = r.std(ddof=1) if len(r) > 1 else 0
    sharpe = mu/sd*np.sqrt(252) if sd > 0 else np.nan
    down = r[r<0].std(ddof=1) if len(r[r<0]) > 1 else 0
    sortino = mu/down*np.sqrt(252) if down > 0 else np.nan
    cr = (1+r).cumprod(); peak = cr.cummax()
    max_dd = float(((cr-peak)/peak).min())
    calmar = mu*252/abs(max_dd) if max_dd < 0 else np.nan
    if len(r) >= 3:
        rng = np.random.default_rng(42)
        boots = [rng.choice(r.values, size=len(r), replace=True).mean() for _ in range(2000)]
        pv = float(np.mean(np.array(boots) <= 0))
    else:
        pv = np.nan
    return {"sharpe":sharpe,"sortino":sortino,"calmar":calmar,
            "max_dd":max_dd,"p_value":pv}

# =============================================================================
# RECOMMENDATIONS
# =============================================================================

def rec_options(iv, fv, hv, trend, mn, days, pcr=None):
    notes, score = [], 0
    if not np.isnan(iv) and not np.isnan(fv) and fv > 0:
        gap = (iv-fv)/fv
        if gap > 0.15:
            score -= 2; notes.append(f"IV ({iv:.1%}) is {gap:.0%} above forecast ({fv:.1%}) — options **rich**.")
        elif gap < -0.15:
            score += 2; notes.append(f"IV ({iv:.1%}) is {abs(gap):.0%} below forecast ({fv:.1%}) — options **cheap**.")
        else:
            notes.append(f"IV ({iv:.1%}) in line with forecast ({fv:.1%}).")
    if trend == "up":
        score += 1; notes.append("Uptrend (50d > 200d MA) — bullish bias.")
    elif trend == "down":
        score -= 1; notes.append("Downtrend (50d < 200d MA) — bearish bias.")
    if days < 14:
        score -= 1; notes.append(f"Only {days}d to expiry — theta risk.")
    if pcr is not None:
        if pcr > 1.3:
            score += 1; notes.append(f"PCR={pcr:.2f} — contrarian bullish.")
        elif pcr < 0.7:
            score -= 1; notes.append(f"PCR={pcr:.2f} — contrarian bearish.")
        else:
            notes.append(f"PCR={pcr:.2f} — neutral.")
    if score >= 2: v = "🟢 LEAN: BUY OPTIONS"
    elif score <= -2: v = "🔴 LEAN: SELL PREMIUM"
    else: v = "⚖️ NEUTRAL"
    return v, notes, score

def rec_futures(S, fwd, mkt, r, q, trend, T, ccy):
    notes, score = [], 0
    carry = r - q
    lbl = "contango" if carry > 0 else "backwardation"
    notes.append(f"Net carry {carry:+.2%} → **{lbl}**. Fair fwd {ccy}{fwd:.2f}.")
    arb = False
    if mkt and mkt > 0:
        mis = (mkt-fwd)/fwd
        if abs(mis) > 0.005:
            arb = True
            if mis > 0:
                score += 2; notes.append(f"Market fut {mis:+.2%} above fair → cash-and-carry arb.")
            else:
                score -= 2; notes.append(f"Market fut {mis:+.2%} below fair → reverse arb.")
    if trend == "up":
        score += 1; notes.append("Uptrend → LONG futures.")
    elif trend == "down":
        score -= 1; notes.append("Downtrend → SHORT futures.")
    if arb:
        v = "🔄 ARB: BUY futures" if score > 0 else "🔄 ARB: SELL futures"
    elif score >= 2: v = "🟢 LEAN: LONG FUTURES"
    elif score <= -2: v = "🔴 LEAN: SHORT FUTURES"
    else: v = "⚖️ NEUTRAL"
    return v, notes, score

# =============================================================================
# PROFESSIONAL REPORT
# =============================================================================

def build_professional_report(rd):
    ccy = rd.get("ccy","$"); tkr = rd.get("ticker","N/A")
    S = rd.get("spot",0); r = rd.get("rate",0); q = rd.get("div_yield",0)
    K = rd.get("strike",0); T = rd.get("tau",0); opt = rd.get("option_type","call")
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    v = rd.get("volatility",{}); pr = rd.get("pricing",{})
    gk = rd.get("greeks",{}); rk = rd.get("risk",{})
    fd = rd.get("futures",{}); bt = rd.get("backtest",{})
    ss = rd.get("scenarios",{}); pc = rd.get("pcr")

    def fv(x, fmt="{:.2%}"):
        return fmt.format(x) if (x is not None and not (isinstance(x,float) and np.isnan(x))) else "N/A"
    def fp(x):
        return f"{ccy}{x:.4f}" if x is not None and np.isfinite(x) else "N/A"

    lines = []
    lines.append("# 📊 QUANT EDGE — INSTITUTIONAL DERIVATIVES ANALYSIS")
    lines.append("")
    lines.append(f"**Instrument:** `{tkr}` | **Report ID:** `QE-{datetime.now().strftime('%Y%m%d-%H%M%S')}`")
    lines.append(f"**Generated:** {now} | **Data Source:** {rd.get('data_source','N/A')}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Executive Summary
    lines.append("## 📌 EXECUTIVE SUMMARY")
    lines.append("")
    lines.append(f"**Underlying:** {tkr} trading at **{ccy}{S:,.2f}**")
    lines.append(f"**Contract Analysed:** {opt.upper()} @ Strike {ccy}{K:,.2f}, "
                  f"{int(T*365)} days to expiry")
    lines.append("")
    lines.append(f"### Key Findings")
    lines.append(f"- **Implied Volatility:** {fv(v.get('iv'))} vs GARCH Forecast: {fv(v.get('garch'))}")
    lines.append(f"- **Model premiums:** {fp(pr.get('bsm'))} (BSM) → {fp(pr.get('heston'))} (Heston)")
    lines.append(f"- **Quoted premium (mid or last):** {fp(pr.get('market'))}")
    lines.append(f"- **Delta:** {gk.get('delta',0):.4f} | **Gamma:** {gk.get('gamma',0):.6f} | "
                  f"**Vega:** {gk.get('vega',0):.4f} | **Theta:** {gk.get('theta',0):.4f}/day")
    if pc is not None:
        lines.append(f"- **Put-Call Ratio (OI):** {pc:.2f} — "
                      f"{'Bearish sentiment' if pc>1 else 'Bullish sentiment' if pc<0.7 else 'Neutral'}")
    lines.append("")
    lines.append(f"### Trading Signals")
    lines.append(f"- **Options:** {rd.get('opt_verdict','N/A')}")
    lines.append(f"- **Futures:** {rd.get('fut_verdict','N/A')}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Market Environment
    lines.append("## 1️⃣ MARKET ENVIRONMENT")
    lines.append("")
    lines.append("| Parameter | Value | Notes |")
    lines.append("|-----------|-------|-------|")
    lines.append(f"| Spot Price | {ccy}{S:,.2f} | Live/last available |")
    lines.append(f"| Risk-Free Rate | {r:.2%} | {rd.get('rate_source','User-adjustable assumption')} |")
    lines.append(f"| Dividend Yield | {q:.2%} | {rd.get('div_source','User-adjustable assumption')} |")
    lines.append(f"| Net Carry (r-q) | {r-q:+.2%} | {'Contango' if r>q else 'Backwardation'} |")
    lines.append(f"| Time to Expiry | {T*365:.0f} days ({T:.4f} yrs) | |")
    lines.append(f"| Moneyness (K/S) | {K/S:.4f} | "
                  f"{'ITM' if (opt=='call' and K<S) or (opt=='put' and K>S) else 'OTM' if abs(K/S-1)>0.02 else 'ATM'} |")
    lines.append("")

    # Section 2: Volatility Analysis
    lines.append("## 2️⃣ VOLATILITY ANALYSIS")
    lines.append("")
    lines.append("### 2.1 Multi-Model Volatility Estimates")
    lines.append("")
    lines.append("| Model | Estimate | Description |")
    lines.append("|-------|----------|-------------|")
    lines.append(f"| Historical (1Y) | {fv(v.get('hist'))} | Realized annualised std dev |")
    lines.append(f"| EWMA (λ=0.94) | {fv(v.get('ewma'))} | Exponentially-weighted moving avg |")
    lines.append(f"| GARCH(1,1) | {fv(v.get('garch'))} | 5-day-ahead conditional forecast |")
    lines.append(f"| XGBoost ML | {fv(v.get('xgb'))} | Gradient boosting on lagged returns |")
    lines.append(f"| Selected contract IV | {fv(v.get('iv'))} | BSM-inverted from market price |")
    lines.append(f"| Model-Free IV | {fv(v.get('mfiv'))} | CBOE VIX-style, all strikes |")
    lines.append("")

    if all(x is not None and np.isfinite(x) for x in (v.get("iv"),v.get("garch"))) and v["garch"]>0:
        vg = (v["iv"] - v["garch"])/v["garch"]*100
        lines.append(f"**Interpretation:** IV is **{vg:+.1f}%** relative to GARCH forecast.")
        if vg > 15:
            lines.append("→ Market pricing significantly higher risk than statistical models suggest. "
                          "Options are **RICH**. Vol-selling strategies favoured.")
        elif vg < -15:
            lines.append("→ Market pricing significantly lower risk than statistical models suggest. "
                          "Options are **CHEAP**. Vol-buying strategies favoured.")
        else:
            lines.append("→ Market pricing broadly consistent with statistical forecasts. No clear vol arbitrage.")
    lines.append("")

    # Section 3: Pricing Model Comparison
    lines.append("## 3️⃣ PRICING MODEL COMPARISON")
    lines.append("")
    lines.append("| Model | Price | Assumption | Advantage |")
    lines.append("|-------|-------|------------|-----------|")
    lines.append(f"| **Black-Scholes-Merton** | {fp(pr.get('bsm'))} | Constant vol, no jumps | Closed-form, fast |")
    lines.append(f"| **Binomial (American)** | {fp(pr.get('binom'))} | Discrete GBM | Handles early exercise |")
    lines.append(f"| **Monte Carlo** | {fp(pr.get('mc'))} ± {pr.get('mc_se',0):.4f} | GBM paths, {pr.get('mc_paths',50000):,} sim | Flexible, path-dependent |")
    lines.append(f"| **Heston Stochastic Vol** | {fp(pr.get('heston'))} | Mean-reverting vol | Captures vol smile |")
    lines.append(f"| **Merton Jump-Diffusion** | {fp(pr.get('merton'))} | GBM + Poisson jumps | Captures tail risk |")
    lines.append(f"| **Quoted premium** | {fp(pr.get('market'))} | Bid/ask midpoint or last | Provider-returned premium |")
    lines.append("")

    if all(x is not None and np.isfinite(x) for x in (pr.get("market"),pr.get("bsm"))) and pr["bsm"]>0:
        diff = (pr["market"] - pr["bsm"])/pr["bsm"]*100
        lines.append(f"**Market vs BSM Divergence:** {diff:+.2f}%")
        if abs(diff) > 5:
            lines.append("→ Meaningful divergence between market and theoretical BSM price. "
                          "Consider Heston/Jump models for a more accurate benchmark.")
    lines.append("")

    # Section 4: Greeks
    lines.append("## 4️⃣ RISK SENSITIVITIES (GREEKS)")
    lines.append("")
    lines.append("### 4.1 First-Order Greeks")
    lines.append("")
    lines.append("| Greek | Symbol | Value | Interpretation |")
    lines.append("|-------|--------|-------|----------------|")
    lines.append(f"| Delta | Δ | {gk.get('delta',0):.4f} | {abs(gk.get('delta',0))*100:.1f}% probability proxy |")
    lines.append(f"| Gamma | Γ | {gk.get('gamma',0):.6f} | Rate of change of Δ |")
    lines.append(f"| Vega | ν | {gk.get('vega',0):.4f} | P&L per 1% vol move |")
    lines.append(f"| Theta | Θ | {gk.get('theta',0):.4f}/day | Daily time decay |")
    lines.append(f"| Rho | ρ | {gk.get('rho',0):.4f} | P&L per 1% rate move |")
    lines.append("")
    lines.append("### 4.2 Second-Order Greeks (Advanced)")
    lines.append("")
    lines.append("| Greek | Value | What It Measures |")
    lines.append("|-------|-------|------------------|")
    lines.append(f"| Vanna | {gk.get('vanna',0):.4f} | Change in Δ as vol changes |")
    lines.append(f"| Volga (Vomma) | {gk.get('volga',0):.4f} | Convexity of Vega |")
    lines.append(f"| Charm | {gk.get('charm',0):.4f} | Change in Δ as time passes |")
    lines.append("")

    # Section 5: Risk
    lines.append("## 5️⃣ VALUE-AT-RISK ANALYSIS")
    lines.append("")
    lines.append(f"**Underlying position notional:** {ccy}{rd.get('pos_val',100000):,} | **Confidence:** {rd.get('var_conf',0.95):.0%} | **Horizon:** 1 day")
    lines.append("")
    lines.append("| Metric | Parametric | Historical Simulation | Interpretation |")
    lines.append("|--------|------------|----------------------|----------------|")
    lines.append(f"| VaR | {ccy}{rk.get('param_var',np.nan):,.0f} | {ccy}{rk.get('hist_var',np.nan):,.0f} | Loss quantile, not a maximum |")
    lines.append(f"| CVaR (Expected Shortfall) | {ccy}{rk.get('param_cvar',np.nan):,.0f} | {ccy}{rk.get('hist_cvar',np.nan):,.0f} | Avg loss beyond VaR |")
    lines.append("")

    # Section 6: Stress Test
    if ss:
        lines.append("## 6️⃣ STRESS TEST SCENARIOS")
        lines.append("")
        lines.append("| Scenario | Approx P&L | Exact P&L | Impact |")
        lines.append("|----------|-----------|-----------|--------|")
        for name, val in ss.items():
            impact = "🟢 Profit" if val["exact_pnl"] > 0 else "🔴 Loss"
            lines.append(f"| {name} | {ccy}{val['approx_pnl']:+.2f} | {ccy}{val['exact_pnl']:+.2f} | {impact} |")
        lines.append("")

    # Section 7: Futures
    lines.append("## 7️⃣ FUTURES & FORWARD ANALYSIS")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"| Spot | {ccy}{S:,.2f} |")
    lines.append(f"| Theoretical Fair Forward | {ccy}{fd.get('theoretical',0):.2f} |")
    lines.append(f"| Cost-of-Carry | {fd.get('carry',0):+.2%} |")
    lines.append(f"| Term Structure | {'Contango' if fd.get('carry',0)>0 else 'Backwardation'} |")
    lines.append("")

    # Section 8: Backtest
    if bt.get("df") is not None and not bt["df"].empty:
        lines.append("## 8️⃣ WALK-FORWARD BACKTEST")
        lines.append("")
        lines.append("**Strategy:** Sell vol when EWMA > Historical × (1 + threshold)")
        lines.append("")
        lines.append("| Window | Signal | Train EWMA | Train Hist | Realized | P&L |")
        lines.append("|--------|--------|-----------|------------|----------|-----|")
        for _, row in bt["df"].iterrows():
            lines.append(f"| W{int(row['window'])} | {row['signal']} | "
                          f"{row.get('ewma_vol',0):.2%} | {row.get('hist_vol',0):.2%} | "
                          f"{row.get('realized_vol',0):.2%} | {row.get('approx_pnl',0):+.4f} |")
        lines.append("")
        ps = bt.get("perf_stats", {})
        if ps:
            lines.append("**Performance Metrics:**")
            lines.append("")
            lines.append(f"- Sharpe Ratio: **{ps.get('sharpe',0):.2f}**")
            lines.append(f"- Sortino Ratio: **{ps.get('sortino',0):.2f}**")
            lines.append(f"- Calmar Ratio: **{ps.get('calmar',0):.2f}**")
            lines.append(f"- Max Drawdown: **{ps.get('max_dd',0):.2%}**")
            pv = ps.get("p_value", np.nan)
            if not np.isnan(pv):
                lines.append(f"- Bootstrap p-value: **{pv:.3f}** "
                              f"({'✅ Statistically significant' if pv<0.05 else '⚠️ Not significant'})")
        lines.append("")

    # Section 9: Recommendations
    lines.append("## 9️⃣ TRADING RECOMMENDATIONS")
    lines.append("")
    lines.append("### Options Strategy")
    lines.append(f"**{rd.get('opt_verdict','N/A')}**")
    lines.append("")
    for n in rd.get("opt_notes", []):
        lines.append(f"- {n}")
    lines.append("")
    lines.append("### Futures Strategy")
    lines.append(f"**{rd.get('fut_verdict','N/A')}**")
    lines.append("")
    for n in rd.get("fut_notes", []):
        lines.append(f"- {n}")
    lines.append("")

    # Disclaimer
    lines.append("---")
    lines.append("")
    lines.append("## ⚠️ DISCLAIMER")
    lines.append("")
    lines.append("This report is generated by **QUANT EDGE**, an educational quantitative finance tool. "
                  "All models, pricing outputs, risk metrics, and recommendations are for **research and "
                  "educational purposes only**. They do not constitute investment advice, financial advice, "
                  "trading advice, or any other sort of advice. Past performance is not indicative of future "
                  "results. Options and futures trading involves substantial risk of loss and is not suitable "
                  "for all investors. Please conduct your own research and consult with a qualified financial "
                  "advisor before making any trading decisions.")
    lines.append("")
    lines.append(f"*QUANT EDGE Report ID: QE-{datetime.now().strftime('%Y%m%d-%H%M%S')} | "
                  f"Generated {now}*")

    return "\n".join(lines)


def build_snapshot_pdf(snapshot_df, pricing_df, greeks_dict, risk_dict, source, currency):
    """Create a print-friendly PDF from the same computed snapshot as the dashboard."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from xml.sax.saxutils import escape
    stream = io.BytesIO()
    styles = getSampleStyleSheet()
    styles["Title"].textColor = colors.HexColor("#0F172A")
    styles["Heading2"].textColor = colors.HexColor("#0D9488")
    # Core PDF fonts cannot represent the rupee or all provider symbols.
    symbols = {"₹":"INR ", "€":"EUR ", "£":"GBP ", "¥":"JPY ", "₩":"KRW "}
    def safe(value):
        if value is None or (isinstance(value,(float,np.floating)) and not np.isfinite(value)):
            return "N/A"
        if isinstance(value,(float,np.floating)):
            value = f"{value:,.6g}"
        val = str(value)
        for char, replacement in symbols.items():
            val = val.replace(char,replacement)
        return escape(val.encode("latin-1",errors="replace").decode("latin-1"))
    def table(items, headers=("Metric","Value")):
        rows = [[Paragraph(safe(x),styles["Normal"]) for x in headers]]
        for item in items:
            rows.append([Paragraph(safe(x),styles["Normal"]) for x in item])
        t = Table(rows, colWidths=[205,280],repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#DCEFEA")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F1F5F9")]),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("BOTTOMPADDING",(0,0),(-1,-1),5),
            ("TOPPADDING",(0,0),(-1,-1),5),("LINEBELOW",(0,0),(-1,0),.5,colors.HexColor("#CBD5E1"))
        ]))
        return t
    record=dict(zip(snapshot_df["Metric"],snapshot_df["Value"]))
    key_fields=["Instrument","Quote currency","Underlying","Latest historical daily return",
                "Market implied volatility","Historical volatility","Selected expiry","Selected strike","Option type",
                "BSM premium","Risk-free assumption","Dividend yield assumption"]
    provenance_fields=["Price source","Options source","Chain type","History source","Retrieved","History through",
                       "Risk-free provenance","Rate reference date","Dividend provenance"]
    def display_items(fields):
        for k in fields:
            val=record.get(k)
            if k in ["Latest historical daily return","Market implied volatility","Historical volatility","Risk-free assumption","Dividend yield assumption"] and isinstance(val,(float,np.floating)) and np.isfinite(val):
                val=f"{val:.2%}"
            yield k,val
    elements=[Paragraph("QUANT EDGE | Derivatives research",styles["Title"]),
              Paragraph(safe(record.get("Instrument","Instrument"))+" | "+safe(record.get("Chain type","")),styles["Heading2"]),
              table(display_items(key_fields)),Spacer(1,8),Paragraph("Data sources and assumptions",styles["Heading2"]),
              table(display_items(provenance_fields)),PageBreak(),
              Paragraph("Valuation and exposure",styles["Title"]),
              Paragraph("Option pricing per underlying unit ("+safe(currency)+")",styles["Heading2"]),
              table(pricing_df.itertuples(index=False,name=None),("Model","Premium")),Spacer(1,8),
              Paragraph("Option Greeks (per unit)",styles["Heading2"]),table(greeks_dict.items()),
              Paragraph("Underlying risk measures",styles["Heading2"]),table(risk_dict.items()),
              Spacer(1,10),Paragraph("Research use only. Synthetic option data is not an exchange quote. "
                "VaR and expected shortfall refer to underlying exposure, not an option portfolio.",styles["Normal"]),
              PageBreak(),Paragraph("Complete analytical snapshot",styles["Title"]),
              table(snapshot_df.itertuples(index=False,name=None))]
    def frame(canvas,doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#0F172A"))
        canvas.rect(0,A4[1]-9,A4[0],9,fill=1,stroke=0)
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.line(54,34,A4[0]-54,34)
        canvas.setFont("Helvetica",8)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(54,22,"QUANT EDGE | Research snapshot")
        canvas.drawRightString(A4[0]-54,22,f"Page {doc.page}")
        canvas.restoreState()
    SimpleDocTemplate(stream,pagesize=A4,leftMargin=54,rightMargin=54,topMargin=37,bottomMargin=45,
                      title="QUANT EDGE Derivatives Research",author="QUANT EDGE").build(elements,onFirstPage=frame,onLaterPages=frame)
    return stream.getvalue()

# =============================================================================
# PLOTLY STYLE HELPERS
# =============================================================================

def apply_pro_style(fig, title="", height=400, show_legend=True):
    """Style a Plotly figure while staying theme-agnostic.

    Colors are intentionally left to Streamlit's native theming
    (see st.plotly_chart(..., theme="streamlit") calls below), which
    automatically adapts to the user's light/dark mode. We only set
    structural properties here (height, margins, transparent backgrounds)
    so the chart blends into the surrounding app regardless of theme.
    """
    fig.update_layout(
        height=height,
        title=dict(text=title, x=0.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(0,0,0,0)",
        ) if show_legend else dict(),
        margin=dict(l=50, r=30, t=60, b=50),
    )
    return fig

@st.cache_data(ttl=900, show_spinner=False, max_entries=32)
def compute_contract(hist, chain, market_price, spot, strike, rate, div_yield, tau,
                     option_type, pc_col, xgb_on, n_mc, bsteps, heston_on, merton_on,
                     var_conf, pos_val):
    h_vol = historical_vol(hist["log_return"])
    e_vol = ewma_vol(hist["log_return"])
    g_vol = garch_forecast_vol(hist["log_return"])
    x_vol = xgboost_vol_forecast(hist["log_return"]) if xgb_on else np.nan
    iv = implied_vol(market_price, spot, strike, rate, div_yield, tau, option_type)
    vol_fp = next((v for v in (iv, g_vol, h_vol, e_vol) if np.isfinite(v) and v > 0), 0.25)
    mfiv = model_free_iv(chain, spot, rate, tau) if not chain.empty else np.nan
    pcr_oi, pcr_vol = calculate_pcr(chain) if not chain.empty else (None, None)

    bsm_p = bsm_price(spot, strike, rate, div_yield, vol_fp, tau, option_type)
    binom_p = binomial_price(spot, strike, rate, div_yield, vol_fp, tau,
                               option_type, "american", bsteps)
    mc_p, mc_err = monte_carlo_price(spot, strike, rate, div_yield,
                                       vol_fp, tau, option_type, n_mc)

    heston_p = np.nan; h_params = {}
    if heston_on and not chain.empty:
        sd = []
        for _, rr in chain[chain["type"]==option_type].iterrows():
            mp2 = rr.get(pc_col, np.nan)
            if pd.isna(mp2) or mp2 <= 0: continue
            iv2 = implied_vol(mp2, spot, float(rr["strike"]), rate, div_yield, tau, option_type)
            if not np.isnan(iv2) and 0.01 < iv2 < 3:
                sd.append((float(rr["strike"]), iv2))
        h_params = (calibrate_heston(spot, rate, div_yield, tau,
                                       [x[0] for x in sd], [x[1] for x in sd], option_type)
                     if len(sd) >= 3
                     else {"v0":vol_fp**2,"kappa":2.0,"theta":vol_fp**2,
                             "sigma_v":0.3,"rho":-0.5})
        heston_p = heston_price(spot, strike, rate, div_yield, tau,
                                 h_params["v0"], h_params["kappa"], h_params["theta"],
                                 h_params["sigma_v"], h_params["rho"], option_type)
    merton_p = (merton_jump_price(spot, strike, rate, div_yield, vol_fp, tau,
                                    opt=option_type) if merton_on else np.nan)

    greeks = bsm_greeks(spot, strike, rate, div_yield, vol_fp, tau, option_type)
    hist = hist.copy()
    hist["ma50"] = hist["Close"].rolling(50).mean()
    hist["ma200"] = hist["Close"].rolling(200).mean()
    lma = hist.dropna(subset=["ma50","ma200"])
    trend = ("up" if not lma.empty and lma.iloc[-1]["ma50"] > lma.iloc[-1]["ma200"]
              else ("down" if not lma.empty else "flat"))
    var_dict = calculate_var_cvar(hist["log_return"], var_conf, 1, pos_val)
    fwd = theoretical_forward_price(spot, rate, div_yield, tau)

    return (h_vol, e_vol, g_vol, x_vol, iv, vol_fp, mfiv, pcr_oi, pcr_vol, bsm_p, binom_p, mc_p, mc_err, heston_p, h_params, merton_p, greeks, hist, trend, var_dict, fwd)

# =============================================================================
# STREAMLIT WORKSPACE
# =============================================================================

st.set_page_config(
    page_title="QUANT EDGE | Derivatives Research",
    layout="wide",
    page_icon=":material/monitoring:",
    initial_sidebar_state="expanded",
)

# CSS uses Streamlit's theme variables so its standard Settings light/dark
# selector controls native inputs, charts, backgrounds and text consistently.
st.markdown("""
<style>
:root {
    --qe-border: rgba(128,145,164,.25);
    --qe-surface-1: transparent;
    --qe-surface-2: transparent;
    --qe-text-primary: inherit;
    --qe-text-heading: inherit;
    --qe-text-secondary: inherit;
    --qe-text-muted: inherit;
    --qe-accent: #0d9488;
    --qe-accent-2: #0d9488;
}

[data-testid="stMainBlockContainer"], .main .block-container {
    /* Leave the fixed Streamlit toolbar clear at standard and increased zoom. */
    padding: 5rem 1.65rem 1.8rem!important; max-width: 1780px;
}
[data-testid="stSidebar"] {
    border-right: 1px solid var(--qe-border);
    min-width: 224px;
    max-width: 224px;
}
[data-testid="stSidebar"][aria-expanded="false"] { min-width: 0; }

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .12rem; }
[data-testid="stSidebarUserContent"] {padding-top:.55rem!important;}
/* Keep the icon and label aligned from a common left edge.
   Native Streamlit button styles can otherwise centre the whole icon/label pair. */
[data-testid="stSidebar"] .st-key-qe_navigation [data-testid="stButton"] button {
    display:flex!important;
    justify-content:flex-start!important;
    align-items:center!important;
    text-align:left!important;
    gap:.58rem!important;
    width:100%!important;
    padding-left:.66rem!important;
    padding-right:.48rem!important;
}
[data-testid="stSidebar"] .st-key-qe_navigation [data-testid="stButton"] button > div {
    justify-content:flex-start!important;
    text-align:left!important;
}
[data-testid="stSidebar"] .st-key-qe_navigation button [data-testid="stMarkdownContainer"] {
    flex:1 1 auto!important;
    width:auto!important;
    min-width:0;
    text-align:left!important;
}
[data-testid="stSidebar"] .st-key-qe_navigation button p {
    text-align:left!important;
    margin:0!important;
}
[data-testid="stSidebar"] .st-key-qe_navigation button [data-testid="stIconMaterial"] {
    flex:0 0 1.12rem!important;
    width:1.12rem!important;
    text-align:center!important;
}
[data-testid="stSidebar"] .st-key-qe_navigation h3 {
    text-align:left!important;
    justify-content:flex-start!important;
}

[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {gap:.8rem!important;}
[data-testid="stMainBlockContainer"] h2 {font-size:1.18rem;padding:.15rem 0;}
[data-testid="stMainBlockContainer"] h3 {font-size:1rem;padding:.12rem 0;}
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button {min-height:2rem;padding:.28rem .65rem;}
/* Brand masthead: the workspace retains its native light/dark theme. */
.qe-masthead {
    box-sizing:border-box;
    width:100%;
    padding:.30rem 0 1.05rem;
    margin:0 0 .25rem;
    border-bottom:1px solid var(--qe-border);
}
.qe-masthead h1 {
    display:block!important;
    font-family:inherit;
    font-size:clamp(2rem, 3.5vw, 3.3rem)!important;
    line-height:1.16!important;
    font-weight:820!important;
    letter-spacing:-.045em;
    padding:0!important;
    margin:0!important;
    text-align:left;
    overflow-wrap:anywhere;
}
.qe-masthead .qe-brand-accent {
    color:var(--qe-accent);
}
.qe-masthead .qe-brand-subtitle {
    display:block;
    line-height:1.5;
    font-size:clamp(.82rem,1.25vw,1.02rem);
    font-weight:450;
    opacity:.76;
    padding-top:.42rem;
    margin:0;
    text-align:left;
}
/* Give the primary search workflow its own comfortable control size. */
.st-key-qe_search {
    margin-bottom:.4rem;
}
.st-key-qe_search [data-testid="stTextInput"] [data-baseweb="input"],
.st-key-qe_search [data-testid="stTextInput"] input,
.st-key-qe_search [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    min-height:3rem!important;
    font-size:1rem!important;
    border-radius:8px;
}
.st-key-qe_search [data-testid="stButton"] button {
    min-height:3rem!important;
    font-size:.98rem!important;
    font-weight:650!important;
    padding:.6rem 1rem!important;
    border-radius:8px;
}
.st-key-qe_search [data-testid="stWidgetLabel"] p {
    font-size:.82rem;
    font-weight:600;
}

.qe-instrument-block {
    display:block; box-sizing:border-box;
    padding:.35rem 0 .40rem;
    min-width:0;
}
.qe-instrument {
    display:block; font-size:1.48rem; font-weight:740;
    letter-spacing:-.025em; line-height:1.28;
    padding:0; margin:0;
    overflow-wrap:anywhere;
}
.qe-meta {
    display:block; font-size:.78rem; opacity:.72;
    margin:0; padding:.35rem 0 .30rem;
    line-height:1.55;
    overflow-wrap:anywhere;
}
.qe-status-row {
    display:flex; align-items:flex-start;
    gap:.45rem; flex-wrap:wrap;
    box-sizing:border-box; font-size:.74rem;
    line-height:1.40; margin:0;
    padding:.5rem 0 .85rem;
}
.qe-status {
    display:inline-flex; align-items:center;
    box-sizing:border-box; min-height:1.9rem;
    padding:.30rem .55rem; line-height:1.35;
    border:1px solid var(--qe-border); border-radius:5px; font-weight:550;
    max-width:100%; overflow-wrap:anywhere;
}
.st-key-qe_instrument_header {
    padding-bottom:.3rem;
}
.qe-status-warn {color:#b45309;background:rgba(217,119,6,.09);border-color:rgba(217,119,6,.30);}
.qe-status-ok {color:#0d9488;background:rgba(13,148,136,.07);border-color:rgba(13,148,136,.25);}
.qe-section {margin-top:.25rem;}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
    font-size: .68rem; font-weight: 700; letter-spacing: .09em;
    text-transform: uppercase; color: var(--qe-text-muted); padding-top: .5rem;
}
[data-testid="stSidebar"] [data-testid="stButton"] button {
    justify-content: flex-start; text-align: left; min-height: 2rem;
    padding: .25rem .52rem; font-weight: 550; font-size: .85rem;
    box-shadow: none; border-radius: 6px;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] {
    background: transparent; border: 1px solid transparent;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover {
    background: rgba(128,145,164,.10); border-color: var(--qe-border);
}
.qe-logo {font-size:1.18rem; font-weight: 800; letter-spacing: .035em; line-height:1.2;}
.qe-logo-mark {display:inline-block; color:#0d9488; font-size:1.3rem; margin-right:.32rem;}
.qe-tagline {font-size:.70rem; color:var(--qe-text-muted); margin:.25rem 0 .65rem;}
.qe-section {font-size:1.3rem; font-weight:700; padding:.65rem 0 .4rem;
    border-bottom:1px solid var(--qe-border); margin-bottom:.75rem}
.qe-card {border:1px solid var(--qe-border);border-radius:8px;background:var(--qe-surface-1);}
.qe-card-title,.qe-card-title-cyan {color:var(--qe-accent);}
.qe-card-body {color:var(--qe-text-secondary);}
.qe-card-heading {color:var(--qe-text-heading);}
.qe-module-line {display:flex; align-items:flex-start; justify-content:space-between;gap:.6rem;font-size:.72rem;padding:.24rem 0;border-bottom:1px solid var(--qe-border);}
.qe-module-label {opacity:.75;min-width:0;flex:1;}
.qe-module-value {font-weight:650;font-variant-numeric:tabular-nums;text-align:right;max-width:58%;overflow-wrap:anywhere;}

[data-testid="stMetric"] {
    border:1px solid var(--qe-border); border-radius:8px;
    padding:.48rem .63rem; background:var(--qe-surface-1);
}
[data-testid="stMetricLabel"] {font-size:.73rem;font-weight:600;color:var(--qe-text-secondary);}
[data-testid="stMetricValue"] {font-size:1.28rem;font-variant-numeric:tabular-nums;font-weight:650;}
[data-testid="stMetricDelta"] {font-size:.76rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:8px;}
.stButton > button, .stDownloadButton > button {border-radius:6px;box-shadow:none;}
[data-testid="stDataFrame"] {border-radius:6px;overflow:hidden;}
hr {margin:.8rem 0!important; border-color:var(--qe-border)!important;}
[data-testid="stAppDeployButton"], .stAppDeployButton, .stDeployButton {display:none!important;}
footer {visibility:hidden;}
@media(max-width:800px) {
    [data-testid="stMainBlockContainer"], .main .block-container {padding:5rem .85rem 1.5rem!important;}
    [data-testid="stSidebar"] {min-width:220px;max-width:250px;}
}
</style>
""", unsafe_allow_html=True)

NAV_GROUPS = {
    "Workspace": ["Overview", "Data Monitor", "Option Chain", "Compare", "History"],
    "Analytics": ["Pricing & Volatility", "Greeks", "Portfolio Greeks", "Volatility Surface", "Forecasting"],
    "Research": ["Strategies", "Hedging", "Futures", "Risk", "Backtest", "Report"],
}
NAV_ICONS={"Overview":"dashboard","Data Monitor":"database","Option Chain":"table_chart","Compare":"compare_arrows","History":"history",
           "Pricing & Volatility":"calculate","Greeks":"functions","Portfolio Greeks":"account_balance_wallet",
           "Volatility Surface":"grid_on","Forecasting":"trending_up","Strategies":"schema","Hedging":"shield",
           "Futures":"swap_horiz","Risk":"monitor_heart","Backtest":"query_stats","Report":"description"}
if "qe_history" not in st.session_state: st.session_state.qe_history=[]
if "qe_compare" not in st.session_state: st.session_state.qe_compare={}
if "qe_portfolios" not in st.session_state: st.session_state.qe_portfolios={}
if "qe_section" not in st.session_state:
    st.session_state.qe_section = "Overview"
if "qe_watchlist" not in st.session_state:
    st.session_state.qe_watchlist = []
if "qe_snapshot" not in st.session_state:
    st.session_state.qe_snapshot = None

def go_to(page):
    st.session_state.qe_section = page

def queue_load(symbol, label=None):
    st.session_state.qe_load_request = (symbol, label or symbol)
    st.session_state.qe_section = "Overview"

def queue_refresh(symbol, label):
    st.session_state.qe_load_request = (symbol, label)

def toggle_watch(symbol, label):
    current = list(st.session_state.qe_watchlist)
    if any(sym == symbol for sym, _ in current):
        current = [(sym, name) for sym, name in current if sym != symbol]
    else:
        current.append((symbol, label))
    st.session_state.qe_watchlist = current

def fmt_money(value, currency, digits=2):
    return f"{currency}{value:,.{digits}f}" if value is not None and np.isfinite(value) else "N/A"

def fmt_pct(value):
    return f"{value:.2%}" if value is not None and np.isfinite(value) else "N/A"

def clean_label(label):
    return re.sub(r"^[\s⭐🇮🇳🇺🇸🌐]+", "", str(label)).strip()

# Navigation buttons use callbacks (not radio buttons) so card clicks and
# sidebar clicks share exactly the same persistent navigation state.
with st.sidebar:
    st.markdown('<div class="qe-logo"><span class="qe-logo-mark">◈</span>QUANT EDGE</div>'
                '<div class="qe-tagline">Derivatives research</div>', unsafe_allow_html=True)
    section = st.session_state.qe_section
    with st.container(key="qe_navigation"):
        for group, pages in NAV_GROUPS.items():
            st.markdown(f"### {group}")
            for page in pages:
                st.button(page, icon=f":material/{NAV_ICONS[page]}:", key=f"nav_{page}", use_container_width=True,
                          type="primary" if section == page else "secondary",
                          on_click=go_to, args=(page,))
    with st.expander("Watchlist", expanded=bool(st.session_state.qe_watchlist)):
        if not st.session_state.qe_watchlist:
            st.caption("Save an analysed instrument to this session.")
        for sym, name in st.session_state.qe_watchlist:
            a, b = st.columns([4,1])
            a.button(sym, key=f"watch_open_{sym}", use_container_width=True,
                     on_click=queue_load, args=(sym, name), help=name)
            b.button("×", key=f"watch_remove_{sym}", on_click=toggle_watch, args=(sym, name),
                     help=f"Remove {sym}")
    with st.expander("Analysis settings"):
        n_mc = st.select_slider("Monte Carlo paths", [10_000,25_000,50_000,100_000], value=50_000)
        bsteps = st.select_slider("Binomial tree steps", [100,200,300,500], value=200)
        var_conf = st.slider("VaR confidence level", 0.90, 0.99, 0.95, 0.01)
        pos_val = st.number_input("Underlying position notional", 10_000, 10_000_000, 100_000, 10_000)
        rehedge_n = st.slider("Rehedge every N steps", 1, 10, 1)
        hedge_cost = st.slider("Transaction cost (bps)", 0, 50, 5)
        heston_on = st.checkbox("Heston stochastic vol (on demand)", value=False, help="Enable calibration when needed; it can be computationally expensive.")
        merton_on = st.checkbox("Merton jump-diffusion", value=True)
        xgb_on = st.checkbox("XGBoost vol forecast", value=True)
        surf_exp = st.slider("Expiries for vol surface", 1, 8, 3)
        st.caption("Risk measures use the underlying instrument's returns.")
    with st.expander("Diagnostics"):
        show_debug = st.checkbox("Show provider attempts", value=False)
        st.caption("Use Streamlit Settings to select light or dark mode.")
    st.caption("QUANT EDGE · v4.1.3")

# No optional provider keys are shown: the existing fetch functions do not
# actually make authenticated Polygon/Alpha Vantage/Twelve Data requests.
polygon_key = av_key = td_key = ""

# A prominent masthead welcomes the user and keeps the search workflow visible.
st.markdown(
    '<div class="qe-masthead">'
    '<h1>QUANT <span class="qe-brand-accent">EDGE</span></h1>'
    '<div class="qe-brand-subtitle">Derivatives pricing · Volatility analytics · Risk management</div>'
    '</div>',
    unsafe_allow_html=True,
)

# Search lives in the main workspace instead of consuming sidebar space.
with st.container(key="qe_search"):
    search_col, match_col, action_col = st.columns([2.7, 2.3, 1], vertical_alignment="bottom")
    with search_col:
        raw_query = st.text_input("Search instrument", placeholder="Company name, index or ticker symbol",
                                  key="main_search").strip()
    candidates = search_ticker_live(raw_query) if raw_query else POPULAR_TICKERS
    labels = {sym: clean_label(label) for sym, label in candidates}
    with match_col:
        chosen = st.selectbox("Select matched instrument", list(labels), format_func=lambda sym: labels[sym],
                             key=f"qe_candidate_{raw_query}", index=0) if labels else None
    with action_col:
        st.button("Analyse", type="primary", icon=":material/search:", disabled=chosen is None,
                  use_container_width=True, key="qe_analyse", on_click=queue_load,
                  args=(chosen, labels.get(chosen)))

def fetch_workspace(ticker, display_name):
    spot_h, hist, hist_src = get_spot_and_history(ticker, av_key, td_key)
    if hist is None or hist.empty or spot_h is None or not np.isfinite(spot_h) or spot_h <= 0:
        return None
    hist = hist.copy().sort_index()
    hist = hist[np.isfinite(hist["Close"]) & (hist["Close"] > 0)]
    if len(hist)<2:
        return None
    hist["log_return"] = np.log(hist["Close"] / hist["Close"].shift(1))
    rt_spot, rt_src = get_realtime_spot(ticker, polygon_key, av_key, td_key)
    spot = float(rt_spot) if rt_spot and np.isfinite(rt_spot) and rt_spot > 0 else float(hist["Close"].iloc[-1])
    rt_src = rt_src if rt_spot and np.isfinite(rt_spot) and rt_spot > 0 else f"{hist_src} (last historical close)"
    meta=get_security_metadata(ticker)
    currency=meta["currency"]
    ccy=CURRENCY_SYMBOLS.get(currency,"GBp " if currency=="GBp" else currency+" " if currency!="UNKNOWN" else "")
    benchmark=get_benchmark("GBP" if currency=="GBp" else currency)
    exps_all, chains_all, opt_src, is_synth, debug_log, nse_spot = get_options_data(ticker, polygon_key)
    if nse_spot and np.isfinite(nse_spot) and nse_spot > 0:
        spot, rt_src = float(nse_spot), "NSE India (option chain underlying quote)"
    if exps_all and chains_all:
        exps_all = [e for e in exps_all if e in chains_all and not chains_all[e].empty
                    and str(e) >= datetime.now().strftime("%Y-%m-%d")]
    div_ref=dividend_reference(meta["dividend_info"],spot) if currency!="GBp" else {
        "yield":None,"source":"Quote in pence; dividend cash amount unit not verified"}
    if is_synth or not exps_all or not chains_all:
        exps_all,chains_all=[],{}
        opt_src,is_synth="Synthetic (BSM scenario)",True
    return dict(ticker=ticker, name=meta.get("name") or display_name, spot=spot, hist=hist, hist_src=hist_src,
                rt_src=rt_src, benchmark=benchmark, div_ref=div_ref, currency=currency, meta=meta, ccy=ccy,
                exps_all=exps_all, chains_all=chains_all, opt_src=opt_src,
                is_synth=is_synth, debug_log=debug_log, fetched_at=datetime.now().astimezone())

request = st.session_state.pop("qe_load_request", None)
if request:
    with st.spinner(f"Retrieving market history and options for {request[0]}..."):
        try:
            new_snapshot = fetch_workspace(*request)
        except Exception as exc:
            new_snapshot = None
            st.error(f"Unable to complete data retrieval for {request[0]}: {exc}")
    if new_snapshot is None:
        st.error(f"No usable price history for {request[0]}. Try another instrument or retry. "
                 "No fabricated market prices are displayed.")
        st.session_state.qe_snapshot = None
    else:
        st.session_state.qe_snapshot = new_snapshot

section = st.session_state.qe_section
snapshot = st.session_state.qe_snapshot
if snapshot is None:
    st.title("Research workspace")
    st.write("Select an instrument above to retrieve its market history and available options contracts.")
    st.subheader("Quick access")
    for col, (sym, label) in zip(st.columns(3), [POPULAR_TICKERS[0], POPULAR_TICKERS[5], POPULAR_TICKERS[7]]):
        col.button(sym, key=f"quick_{sym}", help=label, use_container_width=True,
                   on_click=queue_load, args=(sym,label))
    st.caption("Quotes are retrieved on demand. The dashboard does not imply a streaming market feed.")
    st.stop()

ticker_input, display_name = snapshot["ticker"], snapshot["name"]
spot, hist, hist_src = snapshot["spot"], snapshot["hist"].copy(), snapshot["hist_src"]
rt_src, ccy, currency = (snapshot[k] for k in ("rt_src","ccy","currency"))
benchmark,div_ref,meta=(snapshot[k] for k in ("benchmark","div_ref","meta"))
exps_all, chains_all, opt_src, is_synth, debug_log = (
    snapshot[k] for k in ("exps_all","chains_all","opt_src","is_synth","debug_log"))
fetch_time = snapshot["fetched_at"].strftime("%d %b %Y, %H:%M:%S %Z")
last_hist_date = str(pd.Timestamp(hist.index[-1]).date())
with st.container(key="qe_instrument_header"):
    title_col, saved_col, refresh_col = st.columns([6,1,1],vertical_alignment="center")
    with title_col:
        meta_line=" · ".join(str(v) for v in (ticker_input,meta.get("exchange"),currency,meta.get("sector")) if v)
        st.markdown(f'<div class="qe-instrument-block"><div class="qe-instrument">{html.escape(clean_label(display_name.split(" (")[0]))}</div>'
                    f'<div class="qe-meta">{html.escape(meta_line)}</div></div>',unsafe_allow_html=True)
    saved = any(sym == ticker_input for sym, _ in st.session_state.qe_watchlist)
    saved_col.button("Saved" if saved else "Watch",icon=":material/bookmark:" if saved else ":material/bookmark_add:",
                     key="save_current",on_click=toggle_watch,args=(ticker_input,display_name),use_container_width=True,
                     help="Add or remove instrument from your watchlist")
    refresh_col.button("Refresh",icon=":material/refresh:",key="refresh_current",use_container_width=True,
                       on_click=queue_refresh,args=(ticker_input,display_name))
    if is_synth:
        status='<span class="qe-status qe-status-warn">MODEL SCENARIO · no exchange options</span>'
    else:
        status=f'<span class="qe-status qe-status-ok">{html.escape(opt_src)}</span>'
    st.markdown(f'<div class="qe-status-row"><span class="qe-status">{html.escape(rt_src)}</span>{status}'
                f'<span class="qe-status">History: {html.escape(last_hist_date)}</span>'
                f'<span class="qe-status">Retrieved {html.escape(snapshot["fetched_at"].strftime("%H:%M %Z"))}</span></div>',
                unsafe_allow_html=True)

# Fill the KPI row after reading the contract inputs, keeping it above them visually.
overview_kpis=st.container() if section=="Overview" else None
context_key=f"{ticker_input}_{'scenario' if is_synth else 'quoted'}"
rate_default=benchmark.get("rate")
div_default=div_ref.get("yield")
assumption_key=f"{context_key}_{benchmark.get('date') or 'manual'}"
with st.expander("Scenario contract & assumptions" if is_synth else "Contract & assumptions",
                 expanded=section!="Overview" or rate_default is None):
    c1,c2=st.columns(2)
    r_value=c1.number_input(f"Risk-free rate ({'GBP' if currency=='GBp' else currency}, %)",min_value=-10.0,max_value=50.0,
                            value=float(rate_default*100) if rate_default is not None else None,
                            step=.05,format="%.4f",key=f"qe_rate_{assumption_key}")
    d_value=c2.number_input("Dividend yield assumption (%)",min_value=0.0,max_value=100.0,
                            value=float(div_default*100) if div_default is not None else 0.0,
                            format="%.3f",step=.1,key=f"qe_div_{context_key}")
    if r_value is None:
        st.warning("A verified benchmark is unavailable for this currency. Enter a rate to enable valuation; no USD proxy is substituted.")
    if rate_default is not None:
        rt_label=f"{benchmark['source']} · {benchmark.get('date','')}"
        st.caption(rt_label)
        if benchmark.get("url"): st.markdown(f"[View benchmark source]({benchmark['url']})")
    if div_default is None:
        st.caption("Dividend data unavailable. Model assumes 0% unless you enter a yield. This is not a verified zero.")
    else:
        st.caption(f"Dividend source: {div_ref['source']}. You may override the model assumption.")
    if is_synth:
        st.caption("Scenario expiry dates and strikes are model-generated. No exchange quotes, OI or volume are available. Scenario premiums are recomputed when assumptions change.")
    rate=float(r_value/100) if r_value is not None else None
    div_yield=float(d_value/100) if d_value is not None else 0.0
    rate_source=("Manual override" if rate_default is None or (rate is not None and abs(rate-rate_default)>1e-8)
                 else f"{benchmark['source']} ({benchmark.get('date')})")
    div_source=("Assumed zero — provider data unavailable" if div_default is None and div_yield==0
                else "Manual override" if div_default is None or abs(div_yield-div_default)>1e-8 else div_ref["source"])
    if is_synth:
        # No synthetic valuation is surfaced until a rate is chosen.
        vol_scenario=historical_vol(hist["log_return"])
        vol_scenario=vol_scenario if np.isfinite(vol_scenario) and vol_scenario>0 else .25
        exps_all,chains_all=_synthetic_chain(spot,rate if rate is not None else 0,div_yield,vol_scenario)
        st.caption(f"Scenario volatility: {vol_scenario:.2%} ({'historical estimate' if len(hist)>10 else 'illustrative assumption if history is insufficient'}).")
    c1,c2,c3=st.columns([1.3,1.2,1])
    with c1:
        expiry=st.selectbox("Scenario maturity" if is_synth else "Listed expiry",exps_all,index=min(2,len(exps_all)-1),key=f"expiry_{context_key}")
    chain=chains_all.get(expiry,pd.DataFrame())
    strikes=sorted(chain["strike"].dropna().unique().tolist()) if not chain.empty else []
    def_idx=min(range(len(strikes)),key=lambda i:abs(strikes[i]-spot)) if strikes else 0
    with c2:
        strike=float(st.selectbox("Scenario strike" if is_synth else "Listed strike",strikes,index=def_idx,
                                 key=f"strike_{context_key}_{expiry}") if strikes else st.number_input("Strike",value=float(spot)))
    with c3:
        option_type=st.selectbox("Option type",["call","put"],format_func=str.title,key="qe_option_type")
if show_debug and debug_log:
    with st.expander("Provider attempts",expanded=True):
        for line in debug_log: st.text(line)
if rate is None:
    if overview_kpis is not None:
        k1,k2,k3,k4=overview_kpis.columns(4)
        k1.metric("Underlying price",fmt_money(spot,ccy))
        k2.metric("Daily return (last close)",fmt_pct(hist["Close"].iloc[-1]/hist["Close"].iloc[-2]-1))
        k3.metric("Market implied vol","N/A")
        k4.metric("Historical vol",fmt_pct(historical_vol(hist["log_return"])))
    st.info("Enter a currency-appropriate risk-free rate in Contract & assumptions to continue.")
    st.stop()
tau = max((date.fromisoformat(expiry)-date.today()).days,1)/365
pc_col = "mid_price" if "mid_price" in chain.columns else "lastPrice"
rs = chain[(chain["strike"]==strike)&(chain["type"]==option_type)] if not chain.empty else pd.DataFrame()
market_price = float(rs[pc_col].iloc[0]) if not rs.empty and pc_col in rs and pd.notna(rs[pc_col].iloc[0]) else np.nan

with st.spinner("Computing contract analytics..."):
    (h_vol, e_vol, g_vol, x_vol, iv, vol_fp, mfiv, pcr_oi, pcr_vol, bsm_p, binom_p, mc_p, mc_err, heston_p, h_params, merton_p, greeks, hist, trend, var_dict, fwd) = compute_contract(
        hist, chain, market_price, spot, strike, rate, div_yield, tau,
        option_type, pc_col, xgb_on, n_mc, bsteps, heston_on, merton_on, var_conf, pos_val)


# =============================================================================
# SECTION RENDERING
# =============================================================================

# These rows power the dashboard and CSV/XLSX exports; "N/A" stays missing.
quote_value = market_price if not is_synth and np.isfinite(market_price) and market_price>0 else np.nan
market_iv = iv if not is_synth else np.nan
day_change = hist["Close"].iloc[-1] / hist["Close"].iloc[-2] - 1 if len(hist)>=2 else np.nan
if overview_kpis is not None:
    k1,k2,k3,k4=overview_kpis.columns(4)
    k1.metric("Underlying price",fmt_money(spot,ccy))
    k2.metric("Daily return (last close)",fmt_pct(day_change),
              help="Return of the two latest historical closes, not intraday quote change.")
    k3.metric("Market implied vol",fmt_pct(market_iv))
    k4.metric("Historical vol",fmt_pct(h_vol),help="Annualised volatility of up to 252 daily returns.")
var_hist = var_dict.get("hist_var", np.nan)
es_hist = var_dict.get("hist_cvar", np.nan)
dashboard_export = pd.DataFrame([
    ("Instrument", ticker_input), ("Price source", rt_src), ("Options source", opt_src),
    ("History source", hist_src), ("Retrieved", fetch_time), ("History through", last_hist_date),
    ("Chain type", "Synthetic" if is_synth else "Provider-retrieved"), ("Currency symbol", ccy),
    ("Underlying", spot), ("Latest historical daily return", day_change),
    ("Selected expiry", expiry), ("Selected strike", strike), ("Option type", option_type),
    ("Risk-free assumption", rate), ("Risk-free provenance",rate_source), ("Rate reference date",benchmark.get("date") if rate_source!="Manual override" else "Manual"), ("Dividend yield assumption", div_yield), ("Dividend provenance",div_source), ("Quote currency",currency),
    ("Quoted premium (mid or last)", quote_value), ("BSM premium", bsm_p),
    ("Market implied volatility", market_iv), ("Historical volatility", h_vol),
    ("GARCH forecast", g_vol), ("Delta per unit", greeks["delta"]),
    ("Gamma per unit", greeks["gamma"]), ("Vega per 1 vol point", greeks["vega"]),
    ("Underlying notional", pos_val), ("Confidence", var_conf),
    ("1-day historical VaR", var_hist), ("1-day historical expected shortfall", es_hist),
], columns=["Metric","Value"])

def dashboard_card(col, title, lines, target, key):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            items = "".join(f'<div class="qe-module-line"><span class="qe-module-label">{html.escape(str(label))}</span>'
                            f'<span class="qe-module-value">{html.escape(str(value))}</span></div>'
                            for label,value in lines)
            st.markdown(items,unsafe_allow_html=True)
            st.button(f"Open {title.lower()}", key=key, use_container_width=True,
                      on_click=go_to, args=(target,))

if section == "Overview":
    st.caption(f"{'Scenario' if is_synth else 'Contract'}: {option_type.title()} · {expiry} · Strike {fmt_money(strike,ccy)} · {currency} rate {fmt_pct(rate)} · Dividend {fmt_pct(div_yield)}" +
               (" (assumed)" if div_ref.get("yield") is None else ""))
    st.subheader("Market history")
    period, chart_style = st.columns([3,2])
    lookback = period.radio("Range", ["1M","3M","6M","1Y","All"], index=3, horizontal=True, key="price_range",label_visibility="collapsed")
    chart_type = chart_style.radio("Display", ["Candlestick","Line"], horizontal=True, key="price_chart_type",label_visibility="collapsed")
    plot_hist = hist if lookback=="All" else hist.tail({"1M":22,"3M":63,"6M":126,"1Y":252}[lookback])
    has_volume = "Volume" in plot_hist and plot_hist["Volume"].notna().any()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.78,.22],
                        vertical_spacing=.04) if has_volume else go.Figure()
    def add_trace(trace, row=1):
        if has_volume:
            fig.add_trace(trace,row=row,col=1)
        else:
            fig.add_trace(trace)
    if chart_type=="Candlestick" and all(c in plot_hist for c in ("Open","High","Low","Close")):
        add_trace(go.Candlestick(x=plot_hist.index,open=plot_hist.Open,high=plot_hist.High,
                                 low=plot_hist.Low,close=plot_hist.Close,name="OHLC",
                                 increasing_line_color="#0d9488",decreasing_line_color="#dc2626"))
    else:
        add_trace(go.Scatter(x=plot_hist.index,y=plot_hist.Close,name="Close",
                             line=dict(color=PALETTE["primary"],width=2)))
    for name,column,color in [("MA 50","ma50","#d97706"),("MA 200","ma200","#64748b")]:
        if column in plot_hist and plot_hist[column].notna().any():
            add_trace(go.Scatter(x=plot_hist.index,y=plot_hist[column],name=name,line=dict(color=color,width=1.3)))
    if has_volume:
        add_trace(go.Bar(x=plot_hist.index,y=plot_hist.Volume,name="Volume",
                         marker_color="#94a3b8",opacity=.55),row=2)
        fig.update_yaxes(title_text="Volume",row=2,col=1)
        fig.update_yaxes(title_text=ccy,row=1,col=1)
    else:
        fig.update_yaxes(title_text=ccy)
    fig.update_layout(xaxis_rangeslider_visible=False)
    apply_pro_style(fig,"",315,True)
    st.plotly_chart(fig,use_container_width=True,theme="streamlit")
    st.caption(f"Historical OHLC/volume from {hist_src}. Yahoo Finance history is adjusted when used.")
    st.subheader("Analytical modules")
    c1,c2,c3,c4=st.columns(4)
    pricing_diff = bsm_p-quote_value if np.isfinite(quote_value) else np.nan
    dashboard_card(c1,"Data monitor",[
        ("Price provider",rt_src),("Option data", "Synthetic" if is_synth else opt_src),
        ("History through",last_hist_date),("Retrieved",snapshot["fetched_at"].strftime("%H:%M %Z"))],"Data Monitor","card_data")
    dashboard_card(c2,"Option valuation",[
        ("Quoted premium",fmt_money(quote_value,ccy,4)),("BSM theoretical",fmt_money(bsm_p,ccy,4)),
        ("BSM − quote",fmt_money(pricing_diff,ccy,4)),("Pricing volatility",fmt_pct(vol_fp))],"Pricing & Volatility","card_pricing")
    dashboard_card(c3,"Volatility monitor",[
        ("Market IV",fmt_pct(market_iv)),("Historical vol",fmt_pct(h_vol)),
        ("GARCH forecast",fmt_pct(g_vol)),("EWMA",fmt_pct(e_vol))],"Forecasting","card_vol")
    dashboard_card(c4,"Risk monitor",[
        ("Option delta / unit",f"{greeks['delta']:.4f}"),("Gamma / Vega",f"{greeks['gamma']:.4f} / {greeks['vega']:.4f}"),("1-day historical VaR",fmt_money(var_hist,ccy)),
        ("Expected shortfall",fmt_money(es_hist,ccy))],"Risk","card_risk")
    st.caption(f"Risk estimates refer to {fmt_money(pos_val,ccy,0)} of underlying exposure at {var_conf:.0%} confidence, not option portfolio VaR. IV rank requires historical IV data, which is not provided by these feeds.")


    st.download_button("Export dashboard snapshot (.csv)",dashboard_export.to_csv(index=False).encode("utf-8-sig"),
                       f"QUANT_EDGE_{ticker_input}_snapshot.csv","text/csv")

elif section == "Data Monitor":
    st.subheader("Data provenance")
    rows = [
        {"Dataset":"Underlying quote","Provider":rt_src,"Status":"Returned","Timestamp":"Quote timestamp not supplied"},
        {"Dataset":"Historical OHLC","Provider":hist_src,"Status":f"{len(hist):,} observations","Timestamp":last_hist_date},
        {"Dataset":"Option chain","Provider":opt_src,"Status":"Model-generated" if is_synth else f"{len(exps_all)} expiries returned","Timestamp":"Exchange timestamp not supplied"},
        {"Dataset":"Risk-free assumption","Provider":rate_source,"Status":fmt_pct(rate),"Timestamp":benchmark.get("date") if rate_source!="Manual override" else "Manual"},
        {"Dataset":"Dividend assumption","Provider":div_source,"Status":fmt_pct(div_yield),"Timestamp":"Latest metadata / manual"},
    ]
    st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    st.caption(f"Workspace retrieval completed {fetch_time}. This is not the exchange quote timestamp. Historical requests may use a five-minute cache.")
    if benchmark.get("url"): st.markdown(f"[Benchmark reference]({benchmark['url']})")
    st.subheader("Provider attempts")
    for line in debug_log or ["No provider logs returned."]:
        st.text(line)
    st.download_button("Export source and analytics snapshot (.csv)",dashboard_export.to_csv(index=False).encode("utf-8-sig"),
                       f"QUANT_EDGE_{ticker_input}_sources.csv","text/csv")

elif section == "Option Chain":
    st.subheader("Option chain" if not is_synth else "Synthetic option chain")
    st.caption(f"{expiry} · {opt_src} · {currency} per underlying unit. " + ("Scenario premiums only; no market quotes." if is_synth else "Unreturned quote fields remain missing."))
    side = st.radio("Contracts",["Both","Calls","Puts"],horizontal=True,key="chain_side")
    data = chain.copy()
    if side!="Both":
        data = data[data["type"]==("call" if side=="Calls" else "put")]
    if data.empty:
        st.info("No contracts available for this selection.")
    else:
        data["calculated_iv"] = data.apply(lambda row: implied_vol(
            row.get(pc_col,np.nan),spot,row["strike"],rate,div_yield,tau,row["type"]),axis=1)
        data = data.sort_values(["strike","type"])
        display_cols = [c for c in ["type","strike","bid","ask","lastPrice","mid_price","openInterest","volume","calculated_iv"] if c in data]
        table = data[display_cols].rename(columns={"type":"Type","strike":"Strike","bid":"Bid","ask":"Ask",
            "lastPrice":"Last","mid_price":"Mid or last","openInterest":"Open interest","volume":"Volume",
            "calculated_iv":"Model IV"})
        table["Model IV (%)"] = table.pop("Model IV")*100
        if is_synth:
            table=table.drop(columns=["Bid","Ask","Last","Open interest","Volume"],errors="ignore").rename(columns={"Mid or last":"Scenario premium"})
        elif "premium_basis" in data:
            table["Premium basis"]=data["premium_basis"].values
        st.dataframe(table,hide_index=True,use_container_width=True,height=560)
        table = table.assign(Source=opt_src,Expiry=expiry,Instrument=ticker_input)
        st.download_button("Download option chain (.csv)",table.to_csv(index=False).encode("utf-8-sig"),
                           f"QUANT_EDGE_{ticker_input}_{expiry}_chain.csv","text/csv")
        st.subheader("Option chain heatmap")
        choices={"Model IV (%)":"Model IV (%)"}
        if is_synth:
            choices["Model premium"]="Scenario premium"
        else:
            choices.update({"Quoted premium":"Mid or last","Open interest":"Open interest","Volume":"Volume"})
        metric=st.selectbox("Heatmap metric",list(choices),key="chain_heat_metric")
        col=choices[metric]
        if col in table:
            heat=table.pivot_table(index="Type",columns="Strike",values=col,aggfunc="mean")
            if heat.empty or not np.isfinite(heat.to_numpy(dtype=float)).any():
                st.info("No returned values for this heatmap metric.")
            else:
                fig_heat=go.Figure(go.Heatmap(x=heat.columns.tolist(),y=[v.title() for v in heat.index],
                    z=heat.values,colorscale="Teal",hovertemplate="Strike: %{x}<br>%{y}<br>Value: %{z:.3f}<extra></extra>"))
                apply_pro_style(fig_heat,f"{'Scenario ' if is_synth else ''}{metric} by strike",250,False)
                st.plotly_chart(fig_heat,use_container_width=True)


elif section == "Compare":
    st.subheader("Instrument comparison")
    st.caption("Local-currency price returns, not FX-adjusted investor returns. Available date ranges are aligned to common dates.")
    with st.form("compare_form"):
        new_symbols=st.text_input("Additional tickers (comma separated)",placeholder="e.g. RELIANCE.NS, AAPL, MSFT",key="comparison_symbols")
        watch_options=[sym for sym,_ in st.session_state.qe_watchlist if sym!=ticker_input]
        from_watch=st.multiselect("Watchlist instruments",watch_options)
        compare_run=st.form_submit_button("Fetch comparison",type="primary")
    if compare_run:
        symbols=list(dict.fromkeys([ticker_input]+from_watch+[x.strip().upper() for x in new_symbols.split(",") if x.strip()]))[:6]
        comp={}
        with st.spinner("Retrieving comparison histories..."):
            for sym in symbols:
                if sym==ticker_input:
                    h,src,code=hist.copy(),hist_src,currency
                else:
                    try:
                        _,h,src=get_spot_and_history(sym,av_key,td_key)
                        code=get_security_metadata(sym)["currency"]
                    except Exception:
                        h=None
                if h is None or h.empty or "Close" not in h:
                    st.warning(f"No usable market history for {sym}.")
                    continue
                idx=pd.DatetimeIndex(h.index)
                idx=idx.tz_localize(None) if idx.tz is not None else idx
                close=pd.Series(pd.to_numeric(h["Close"],errors="coerce").values,index=idx.normalize()).dropna()
                close=close[close>0].groupby(level=0).last().sort_index()
                if len(close)>=2:comp[sym]={"close":close,"source":src,"currency":code}
        st.session_state.qe_compare=comp
    comp=st.session_state.qe_compare
    if comp:
        range_name=st.radio("Comparison range",["1M","3M","6M","1Y"],index=3,horizontal=True,key="compare_range")
        n={"1M":22,"3M":63,"6M":126,"1Y":252}[range_name]
        joined=pd.concat({sym:v["close"] for sym,v in comp.items()},axis=1,join="inner").dropna().tail(n+1)
        if len(joined)<2:
            st.warning("Not enough common trading dates for a like-for-like comparison.")
        else:
            normed=joined/joined.iloc[0]*100
            returns=joined.pct_change().dropna()
            fig_comp=go.Figure()
            rows=[]
            for sym,v in comp.items():
                fig_comp.add_trace(go.Scatter(x=normed.index,y=normed[sym],name=sym,mode="lines"))
                rows.append({"Instrument":sym,"Currency":v["currency"],"Latest common close":joined[sym].iloc[-1],
                             "Period return":joined[sym].iloc[-1]/joined[sym].iloc[0]-1,
                             "Annualised vol":returns[sym].std(ddof=1)*np.sqrt(252),
                             "First common date":str(joined.index[0].date()),"Last common date":str(joined.index[-1].date()),
                             "Source":v["source"]})
            apply_pro_style(fig_comp,"Rebased performance (100 at first common close)",350)
            st.plotly_chart(fig_comp,use_container_width=True)
            table=pd.DataFrame(rows)
            st.dataframe(table,hide_index=True,use_container_width=True,column_config={
                "Period return":st.column_config.NumberColumn("Period return",format="percent"),
                "Annualised vol":st.column_config.NumberColumn("Annualised vol",format="percent")})
            if len(joined.columns)>1:
                st.subheader("Daily return correlation")
                corr=returns.corr()
                fig_corr=go.Figure(go.Heatmap(z=corr.values,x=list(corr.columns),y=list(corr.index),zmin=-1,zmax=1,
                                              colorscale="RdBu",text=np.round(corr.values,2),texttemplate="%{text}"))
                apply_pro_style(fig_corr,"Correlation on common observations",310,False)
                st.plotly_chart(fig_corr,use_container_width=True)
            st.download_button("Export comparison (.csv)",table.to_csv(index=False).encode("utf-8-sig"),"QE_comparison.csv","text/csv")
    else:
        st.info("Enter one or more tickers, or select from your watchlist, and fetch the comparison.")

elif section == "Portfolio Greeks":
    st.subheader("Portfolio Greeks")
    st.caption(f"Multi-leg option portfolio on {ticker_input} only. Signed quantities and your supplied contract multiplier determine exposure in {currency}. No exchange lot size is assumed.")
    portfolio=st.session_state.qe_portfolios.setdefault(ticker_input,[])
    with st.form(f"portfolio_form_{ticker_input}",clear_on_submit=False):
        p1,p2,p3=st.columns(3)
        leg_type=p1.selectbox("Option type",["call","put"],format_func=str.title,key="port_type")
        leg_exp=p2.selectbox("Maturity",exps_all,index=exps_all.index(expiry),key=f"port_exp_{context_key}")
        leg_strike=p3.number_input("Strike (manual; use listed strikes for market contracts)",min_value=.0001,value=float(strike),format="%.4f")
        p4,p5,p6=st.columns(3)
        qty=p4.number_input("Signed contracts (+long, −short)",min_value=-10000,max_value=10000,value=1,step=1)
        multiplier=p5.number_input("Units per contract",min_value=1,max_value=100000,value=1,step=1)
        leg_vol=p6.number_input("Pricing volatility (%)",min_value=.01,max_value=500.,value=float(max(.01,min(500,vol_fp*100))),step=1.)
        add_leg=st.form_submit_button("Add modelled leg",type="primary")
    if add_leg:
        if qty==0:
            st.warning("Enter a nonzero signed position.")
        elif len(portfolio)>=20:
            st.warning("Portfolio limit: 20 legs.")
        else:
            portfolio.append({"Type":leg_type,"Expiry":leg_exp,"Strike":float(leg_strike),"Contracts":int(qty),
                "Multiplier":int(multiplier),"Volatility":float(leg_vol/100)})
    if portfolio:
        rows=[]
        spot_grid=np.linspace(spot*.7,spot*1.3,101)
        pnl=np.zeros(len(spot_grid))
        for i,leg in enumerate(portfolio):
            t=max((date.fromisoformat(leg["Expiry"])-date.today()).days,0)/365
            size=leg["Contracts"]*leg["Multiplier"]
            v=leg["Volatility"]
            k=leg["Strike"]
            base=bsm_price(spot,k,rate,div_yield,v,t,leg["Type"])
            g=bsm_greeks(spot,k,rate,div_yield,v,t,leg["Type"])
            if t<=0:
                g={key:np.nan for key in g}
            pnl+=size*np.array([bsm_price(x,k,rate,div_yield,v,t,leg["Type"])-base for x in spot_grid])
            rows.append({**leg,"Leg":i+1,"Model value":base*size,**{key:g[key]*size for key in ("delta","gamma","vega","theta","rho")}})
        result=pd.DataFrame(rows)
        totals=result[["Model value","delta","gamma","vega","theta","rho"]].sum(min_count=len(result))
        for col,(name,key) in zip(st.columns(5),[("Net delta","delta"),("Net gamma","gamma"),("Vega / vol point","vega"),("Theta / day","theta"),("Model value","Model value")]):
            col.metric(name,fmt_money(totals[key],ccy,2) if key=="Model value" else f"{totals[key]:,.4f}")
        if result[["delta","gamma","vega","theta","rho"]].isna().any().any():
            st.warning("One or more legs have expired. Greeks are unavailable until those legs are removed.")
        st.dataframe(result,hide_index=True,use_container_width=True)
        fig_port=go.Figure(go.Scatter(x=spot_grid,y=pnl,mode="lines",line=dict(color=PALETTE["primary"],width=2.5)))
        fig_port.add_hline(y=0,line_dash="dash")
        fig_port.add_vline(x=spot,line_dash="dot")
        fig_port.update_yaxes(title=f"P&L ({currency})")
        fig_port.update_xaxes(title=f"Underlying ({currency})")
        apply_pro_style(fig_port,"Immediate spot shock: model value change, constant IV/time",340,False)
        st.plotly_chart(fig_port,use_container_width=True)
        st.caption("Per-unit BSM Greeks × signed contracts × supplied units. Scenario excludes premiums paid, execution costs and margin; it is not realised trading P&L.")
        r1,r2=st.columns([3,1])
        remove=r1.selectbox("Remove leg",list(range(1,len(portfolio)+1)),key="remove_leg_select")
        if r2.button("Remove leg",key="remove_leg"):
            portfolio.pop(remove-1);st.rerun()
        st.download_button("Export portfolio Greeks (.csv)",result.to_csv(index=False).encode("utf-8-sig"),f"QE_{ticker_input}_portfolio.csv","text/csv")
    else:
        st.info("Add long or short modelled option legs to obtain net Greeks and scenario exposure.")

elif section == "History":
    st.subheader("Saved analysis sessions")
    st.caption("Save an immutable analytical snapshot for later comparison. History is private to the current Streamlit session unless you download an archive. It is not stored in a shared server database.")
    if st.button("Save current analysis",key="history_save",type="primary"):
        record=dict(zip(dashboard_export["Metric"],dashboard_export["Value"]))
        record["Saved at"]=datetime.now().astimezone().isoformat(timespec="seconds")
        st.session_state.qe_history=([record]+st.session_state.qe_history)[:100]
        st.success("Current snapshot saved to this session.")
    archive=st.session_state.qe_history
    if archive:
        records=pd.DataFrame(archive)
        summary_cols=[c for c in ["Saved at","Instrument","Quote currency","Underlying","Market implied volatility","Historical volatility","Selected expiry","Selected strike","Chain type","BSM premium"] if c in records]
        st.dataframe(records[summary_cols],hide_index=True,use_container_width=True)
        idx=st.selectbox("Review saved snapshot",list(range(len(archive))),
                         format_func=lambda i:f'{archive[i].get("Instrument","")} · {archive[i].get("Saved at","")}')
        st.dataframe(pd.DataFrame(list(archive[idx].items()),columns=["Metric","Saved value"]).astype(str),hide_index=True,use_container_width=True)
        st.download_button("Download complete history (.csv)",records.to_csv(index=False).encode("utf-8-sig"),"QE_analysis_history.csv","text/csv")
    else: st.info("No saved analytical snapshots yet.")
    with st.expander("Restore a previously downloaded history"):
        restored=st.file_uploader("Select an exported QUANT EDGE history CSV",type=["csv"],key="history_upload")
        if restored is not None and st.button("Import archive",key="history_import"):
            try:
                if restored.size>2_000_000: raise ValueError("Archive exceeds 2 MB.")
                loaded=pd.read_csv(restored)
                if not {"Instrument","Saved at","Chain type"}.issubset(loaded.columns):
                    raise ValueError("File is not a QUANT EDGE history archive.")
                st.session_state.qe_history=(loaded.head(100).to_dict("records")+st.session_state.qe_history)[:100]
                st.rerun()
            except Exception as exc:
                st.error(f"Could not import: {exc}")

elif section == "Pricing & Volatility":
    st.markdown('<div class="qe-section">Pricing & Volatility Analysis</div>',
                  unsafe_allow_html=True)

    # Vol metrics
    st.markdown("### Volatility Estimates")
    v1, v2, v3, v4, v5, v6 = st.columns(6)
    v1.metric("Historical", f"{h_vol:.1%}" if not np.isnan(h_vol) else "N/A")
    v2.metric("EWMA", f"{e_vol:.1%}" if not np.isnan(e_vol) else "N/A")
    v3.metric("GARCH", f"{g_vol:.1%}" if not np.isnan(g_vol) else "N/A")
    v4.metric("XGBoost", f"{x_vol:.1%}" if not np.isnan(x_vol) else "N/A")
    v5.metric("Synthetic implied" if is_synth else "Implied", f"{iv:.1%}" if not np.isnan(iv) else "N/A")
    v6.metric("Model-Free IV", f"{mfiv:.1%}" if not is_synth and not np.isnan(mfiv) else "N/A")

    if pcr_oi is not None:
        p1, p2 = st.columns(2)
        p1.metric("Put-Call Ratio (OI)", f"{pcr_oi:.2f}",
                   "Bearish" if pcr_oi > 1 else "Bullish")
        if pcr_vol is not None:
            p2.metric("Put-Call Ratio (Vol)", f"{pcr_vol:.2f}",
                       "Bearish" if pcr_vol > 1 else "Bullish")

    # Vol time series
    rv21 = realized_vol_series(hist["log_return"], 21)
    rv63 = realized_vol_series(hist["log_return"], 63)
    lam_e = 0.94
    var_e = hist["log_return"].dropna().iloc[0]**2
    evals = []
    for ret in hist["log_return"].dropna():
        var_e = lam_e*var_e + (1-lam_e)*ret**2
        evals.append(np.sqrt(var_e*252))
    ewma_s = pd.Series(evals, index=hist["log_return"].dropna().index)

    fig_v = go.Figure()
    fig_v.add_trace(go.Scatter(x=rv21.index, y=rv21, name="21d Realized",
                                 line=dict(color=PALETTE["primary"], width=2)))
    fig_v.add_trace(go.Scatter(x=rv63.index, y=rv63, name="63d Realized",
                                 line=dict(color=PALETTE["secondary"], width=2)))
    fig_v.add_trace(go.Scatter(x=ewma_s.index, y=ewma_s, name="EWMA",
                                 line=dict(color=PALETTE["warning"], width=1.5, dash="dot")))
    if not is_synth and not np.isnan(iv):
        fig_v.add_hline(y=float(iv), line_dash="dash", line_color=PALETTE["danger"],
                          annotation_text=f"Current IV: {iv:.1%}",
                          annotation_font=dict(color=PALETTE["danger"]))
    fig_v.update_yaxes(tickformat=".0%")
    apply_pro_style(fig_v, "Realized vs Implied Volatility", 420)
    st.plotly_chart(fig_v, use_container_width=True, theme="streamlit")

    st.markdown("### Option Pricing — Multi-Model Comparison")
    st.caption("BSM and other models use the selected implied volatility when it can be solved. A small BSM–quote difference is therefore not independent evidence of mispricing.")
    if is_synth:
        st.info("The reference premium is generated by BSM, not observed in the market.")

    if not heston_on:
        st.caption("Enable Heston calibration in Analysis settings to calculate its premium.")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("BSM", f"{ccy}{bsm_p:.4f}")
    m2.metric("Binomial", f"{ccy}{binom_p:.4f}")
    m3.metric("Monte Carlo", f"{ccy}{mc_p:.4f}", f"±{mc_err:.4f}")
    m4.metric("Heston", f"{ccy}{heston_p:.4f}" if not np.isnan(heston_p) else "N/A")
    m5.metric("Merton", f"{ccy}{merton_p:.4f}" if not np.isnan(merton_p) else "N/A")
    m6.metric("Synthetic premium" if is_synth else "Quoted premium", fmt_money(market_price, ccy, 4))

    mnames = ["BSM","Binomial","Monte Carlo","Heston","Merton JD","Synthetic premium" if is_synth else "Quoted premium"]
    mprices = [bsm_p, binom_p, mc_p,
                heston_p if np.isfinite(heston_p) else None,
                merton_p if np.isfinite(merton_p) else None,
                market_price if np.isfinite(market_price) else None]
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["success"],
               PALETTE["warning"], PALETTE["danger"], PALETTE["muted"]]

    fig_b = go.Figure()
    fig_b.add_trace(go.Bar(
        x=mnames, y=mprices, marker=dict(color=colors, line=dict(color="#0b0f1a", width=1)),
        text=[fmt_money(v, ccy, 4) if v is not None else "" for v in mprices], textposition="outside",
        hovertemplate="<b>%{x}</b><br>Price: %{text}<extra></extra>",
    ))
    if not np.isnan(market_price):
        fig_b.add_hline(y=float(market_price), line_dash="dash",
                         annotation_text="Synthetic reference" if is_synth else "Quote (mid or last)", annotation_position="right")
    apply_pro_style(fig_b, "Pricing Model Comparison", 400, show_legend=False)
    fig_b.update_yaxes(title_text=f"Price ({ccy})")
    st.plotly_chart(fig_b, use_container_width=True, theme="streamlit")

    # IV Smile
    if not chain.empty:
        st.markdown("### Scenario volatility profile" if is_synth else "### Implied Volatility Smile")
        smile = []
        for _, rr in chain[chain["type"]==option_type].iterrows():
            mp2 = rr.get(pc_col, np.nan)
            if pd.isna(mp2) or mp2 <= 0: continue
            k2 = float(rr["strike"])
            iv2 = implied_vol(mp2, spot, k2, rate, div_yield, tau, option_type)
            if not np.isnan(iv2) and 0.01 < iv2 < 3:
                smile.append({"strike":k2, "iv":iv2, "moneyness":k2/spot,
                                "oi":float(rr.get("openInterest",0) or 0)})
        if smile:
            sdf = pd.DataFrame(smile).sort_values("strike")
            fig_sm = make_subplots(specs=[[{"secondary_y":True}]])
            fig_sm.add_trace(go.Scatter(
                x=sdf["moneyness"], y=sdf["iv"], mode="lines+markers", name="IV",
                line=dict(color=PALETTE["primary"], width=2.5),
                marker=dict(size=8, color=PALETTE["primary"])
            ), secondary_y=False)
            if not is_synth and sdf["oi"].notna().any():
                fig_sm.add_trace(go.Bar(x=sdf["moneyness"],y=sdf["oi"],name="Open Interest",
                                 marker=dict(color=PALETTE["secondary"],opacity=.3)),secondary_y=True)
            fig_sm.add_vline(x=1.0, line_dash="dash", line_color=PALETTE["accent"],
                              annotation_text="ATM")
            fig_sm.update_yaxes(title_text="Implied Vol", tickformat=".0%", secondary_y=False)
            fig_sm.update_yaxes(title_text="Open Interest", secondary_y=True)
            fig_sm.update_xaxes(title_text="Moneyness (K/S)")
            apply_pro_style(fig_sm, "Synthetic profile (model-generated)" if is_synth else "IV smile / open interest", 370)
            st.plotly_chart(fig_sm, use_container_width=True, theme="streamlit")

elif section == "Greeks":
    st.markdown('<div class="qe-section">Risk Sensitivities (Greeks)</div>',
                  unsafe_allow_html=True)

    g1, g2, g3, g4, g5 = st.columns(5)
    g1.metric("Δ Delta", f"{greeks['delta']:.4f}")
    g2.metric("Γ Gamma", f"{greeks['gamma']:.6f}")
    g3.metric("ν Vega", f"{greeks['vega']:.4f}")
    g4.metric("Θ Theta/d", f"{greeks['theta']:.4f}")
    g5.metric("ρ Rho", f"{greeks['rho']:.4f}")

    st.markdown("### Second-Order Greeks")
    s1, s2, s3 = st.columns(3)
    s1.metric("Vanna", f"{greeks['vanna']:.4f}")
    s2.metric("Volga", f"{greeks['volga']:.4f}")
    s3.metric("Charm", f"{greeks['charm']:.4f}")

    # Greeks vs Spot
    sr_range = np.linspace(spot*0.7, spot*1.3, 100)
    deltas = [bsm_greeks(s2, strike, rate, div_yield, vol_fp, tau, option_type)["delta"] for s2 in sr_range]
    gammas = [bsm_greeks(s2, strike, rate, div_yield, vol_fp, tau, option_type)["gamma"] for s2 in sr_range]
    vannas = [bsm_greeks(s2, strike, rate, div_yield, vol_fp, tau, option_type)["vanna"] for s2 in sr_range]
    charms = [bsm_greeks(s2, strike, rate, div_yield, vol_fp, tau, option_type)["charm"] for s2 in sr_range]

    fig_gk = make_subplots(rows=2, cols=2,
                            subplot_titles=("Delta", "Gamma", "Vanna", "Charm"),
                            vertical_spacing=0.14, horizontal_spacing=0.10)
    for arr, r_, c_, col in [(deltas,1,1,PALETTE["primary"]),
                                (gammas,1,2,PALETTE["secondary"]),
                                (vannas,2,1,PALETTE["warning"]),
                                (charms,2,2,PALETTE["success"])]:
        fig_gk.add_trace(go.Scatter(x=sr_range, y=arr, line=dict(color=col, width=2.5),
                                     fill="tozeroy", fillcolor=col.replace(")",",0.1)").replace("rgb","rgba"),
                                     showlegend=False), row=r_, col=c_)
        fig_gk.add_vline(x=float(spot), line_dash="dash",
                          opacity=0.5, row=r_, col=c_)
    apply_pro_style(fig_gk, "Greeks vs Spot Price", 550, show_legend=False)
    st.plotly_chart(fig_gk, use_container_width=True, theme="streamlit")

elif section == "Volatility Surface":
    st.markdown('<div class="qe-section">Volatility Surface</div>', unsafe_allow_html=True)

    sel_exp = exps_all[:min(surf_exp, len(exps_all))]
    with st.spinner("Building surface..."):
        surf_df = build_vol_surface(
            {e:chains_all[e] for e in sel_exp if e in chains_all},
            spot, rate, div_yield, option_type)

    if surf_df.empty:
        st.warning("Not enough data to build vol surface.")
    else:
        pivot = surf_df.pivot_table(values="iv", index="expiry",
                                     columns="strike", aggfunc="mean").sort_index()
        col_vals = np.array([float(c) for c in pivot.columns])
        closest = float(col_vals[np.argmin(np.abs(col_vals-strike))])

        surface_view=st.radio("Surface view",["Heatmap","3D surface"],horizontal=True,key="surface_view")
        if surface_view=="3D surface":
            # Numeric maturities allow plotting the true spacing between returned expiries.
            maturity=[max((date.fromisoformat(e)-date.today()).days,1) for e in pivot.index]
            fig_sf=go.Figure(go.Surface(x=[float(k) for k in pivot.columns],y=maturity,z=pivot.values,
                                      colorscale="Teal",connectgaps=False,colorbar=dict(title="IV",tickformat=".0%"),
                                      hovertemplate="Strike: %{x}<br>Days: %{y}<br>IV: %{z:.2%}<extra></extra>"))
            fig_sf.update_layout(scene=dict(xaxis_title="Strike",yaxis_title="Days to maturity",
                                           zaxis=dict(title="Annualised volatility",tickformat=".0%")))
        else:
            fig_sf=go.Figure(go.Heatmap(z=pivot.values,x=[float(k) for k in pivot.columns],y=pivot.index.tolist(),
                                      colorscale="Teal",colorbar=dict(title="IV",tickformat=".0%",thickness=15),
                                      hovertemplate="Strike: %{x}<br>Expiry: %{y}<br>IV: %{z:.2%}<extra></extra>"))
            fig_sf.add_vline(x=closest,line_dash="dash",annotation_text=f"K={strike:.0f}")
            fig_sf.update_xaxes(title="Strike");fig_sf.update_yaxes(title="Expiry")
        apply_pro_style(fig_sf,"Synthetic volatility profile (model-generated)" if is_synth else "Implied volatility surface",420,False)
        st.plotly_chart(fig_sf,use_container_width=True,theme="streamlit")
        st.caption("Only returned or explicitly modelled strikes and maturities are plotted. Missing grid points are not extrapolated.")

        # Term structure
        st.markdown("### Synthetic term structure" if is_synth else "### ATM Volatility Term Structure")
        term_rows = []
        for e2 in sel_exp:
            try:
                t2 = max((date.fromisoformat(e2)-date.today()).days,1)/365
            except Exception:
                continue
            c2 = chains_all.get(e2, pd.DataFrame())
            if c2.empty: continue
            sub = c2[c2["type"]==option_type]
            if sub.empty: continue
            atm_k = float(sub.iloc[(sub["strike"]-spot).abs().argsort()[:1]]["strike"].values[0])
            arow = sub[sub["strike"]==atm_k]
            if arow.empty: continue
            mp2 = arow[pc_col if pc_col in arow.columns else "lastPrice"].iloc[0]
            iv2 = implied_vol(mp2, spot, atm_k, rate, div_yield, t2, option_type)
            if not np.isnan(iv2) and 0.01 < iv2 < 3:
                term_rows.append({"days": float(t2*365), "atm_iv": iv2, "expiry": e2})
        if term_rows:
            tdf = pd.DataFrame(term_rows).sort_values("days")
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(
                x=tdf["days"], y=tdf["atm_iv"], mode="lines+markers",
                line=dict(color=PALETTE["primary"], width=3),
                marker=dict(size=12, color=PALETTE["primary"]),
                fill="tozeroy", fillcolor="rgba(13,148,136,0.1)",
                hovertemplate="Days: %{x:.0f}<br>ATM IV: %{y:.2%}<extra></extra>",
            ))
            if not np.isnan(h_vol):
                fig_ts.add_hline(y=float(h_vol), line_dash="dash",
                                  line_color=PALETTE["warning"],
                                  annotation_text=f"Hist Vol {h_vol:.1%}")
            fig_ts.update_yaxes(title="ATM Implied Vol", tickformat=".0%")
            fig_ts.update_xaxes(title="Days to Expiry")
            apply_pro_style(fig_ts, "Scenario term structure" if is_synth else "ATM IV Term Structure", 350, show_legend=False)
            st.plotly_chart(fig_ts, use_container_width=True, theme="streamlit")

elif section == "Forecasting":
    st.markdown('<div class="qe-section">Volatility Forecasting Models</div>',
                  unsafe_allow_html=True)

    # Model comparison
    forecasts = {
        "Historical (252d)": h_vol,
        "EWMA (λ=0.94)": e_vol,
        "GARCH(1,1)": g_vol,
        "XGBoost ML": x_vol,
        "Model-Free IV": mfiv if not is_synth else np.nan,
        ("Synthetic implied vol" if is_synth else "Market IV"): iv,
    }
    fc_valid = {k:v for k,v in forecasts.items() if v is not None and not np.isnan(v)}

    if fc_valid:
        st.markdown("### Model Forecast Comparison")
        fig_fc = go.Figure(go.Bar(
            x=list(fc_valid.keys()), y=list(fc_valid.values()),
            marker=dict(color=[PALETTE["primary"], PALETTE["secondary"],
                                 PALETTE["success"], PALETTE["warning"],
                                 PALETTE["accent"], PALETTE["danger"]][:len(fc_valid)]),
            text=[f"{v:.1%}" for v in fc_valid.values()], textposition="outside",
        ))
        fig_fc.update_yaxes(tickformat=".0%", title="Annualised Vol")
        apply_pro_style(fig_fc, "Volatility Forecast — Cross-Model Comparison", 380, show_legend=False)
        st.plotly_chart(fig_fc, use_container_width=True, theme="streamlit")

    # GARCH conditional vol
    if HAS_ARCH and len(hist["log_return"].dropna()) > 100:
        st.markdown("### GARCH(1,1) Conditional Volatility Time Series")
        try:
            rs = hist["log_return"].dropna()*100
            gf = arch_model(rs, vol="Garch", p=1, q=1).fit(disp="off")
            cv = gf.conditional_volatility/100*np.sqrt(252)
            fig_g = go.Figure()
            fig_g.add_trace(go.Scatter(
                x=cv.index, y=cv, name="GARCH Cond. Vol",
                line=dict(color=PALETTE["success"], width=2),
                fill="tozeroy", fillcolor="rgba(16,185,129,0.1)",
            ))
            fig_g.update_yaxes(tickformat=".0%")
            apply_pro_style(fig_g, "GARCH(1,1) Historical Conditional Volatility", 380, show_legend=False)
            st.plotly_chart(fig_g, use_container_width=True, theme="streamlit")
            st.caption(f"**Model parameters:** ω={gf.params.get('omega',0):.2e}, "
                        f"α={gf.params.get('alpha[1]',0):.4f}, "
                        f"β={gf.params.get('beta[1]',0):.4f}, "
                        f"Persistence (α+β)={gf.params.get('alpha[1]',0)+gf.params.get('beta[1]',0):.4f}")
        except Exception as e:
            st.info(f"GARCH chart unavailable: {e}")

    # Return distribution
    st.markdown("### Return Distribution Analysis")
    ret_c = hist["log_return"].dropna()
    fig_r = go.Figure()
    fig_r.add_trace(go.Histogram(
        x=ret_c, nbinsx=80, histnorm="probability density",
        marker=dict(color=PALETTE["primary"], opacity=0.6),
        name="Observed"
    ))
    xr = np.linspace(ret_c.min(), ret_c.max(), 200)
    fig_r.add_trace(go.Scatter(
        x=xr, y=norm.pdf(xr, ret_c.mean(), ret_c.std()),
        name="Normal Fit", line=dict(color=PALETTE["warning"], width=2.5),
    ))
    fig_r.update_xaxes(title="Log Return")
    fig_r.update_yaxes(title="Density")
    apply_pro_style(fig_r, "Return Distribution vs Normal", 380)
    st.plotly_chart(fig_r, use_container_width=True, theme="streamlit")

    # Skew/kurtosis
    skew = ret_c.skew(); kurt = ret_c.kurtosis()
    sk1, sk2, sk3 = st.columns(3)
    sk1.metric("Skewness", f"{skew:.4f}", "Negative tail" if skew < -0.1 else "Positive tail" if skew > 0.1 else "Symmetric")
    sk2.metric("Excess Kurtosis", f"{kurt:.4f}", "Heavy tails" if kurt > 1 else "Normal-ish")
    sk3.metric("Sample Size", f"{len(ret_c):,} days")

elif section == "Strategies":
    st.markdown('<div class="qe-section">Multi-Leg Strategy Builder</div>', unsafe_allow_html=True)

    sc1, sc2, sc3 = st.columns([2,1,1])
    with sc1:
        sname = st.selectbox("Strategy", list(STRATEGIES.keys()))
    with sc2:
        svol = st.slider("Vol (%)", 5, 150, min(150, max(5, int(vol_fp*100)))) / 100
    with sc3:
        stau = st.slider("Days", 7, 365, min(365, max(7, int(tau*365))))

    sr2, pnl2, nprem, linfo, bes, maxp, maxl = strategy_payoff(
        sname, spot, rate, div_yield, svol, stau/365)

    ldf = pd.DataFrame(linfo)
    st.dataframe(ldf, use_container_width=True, hide_index=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Net Premium", f"{ccy}{nprem:.4f}", "Received" if nprem > 0 else "Paid")
    m2.metric("Breakevens", ", ".join([f"{ccy}{b:.2f}" for b in bes]) or "None")
    m3.metric("Max Profit", f"{ccy}{maxp:.2f}" if maxp < 1e5 else "Unlimited")
    m4.metric("Max Loss", f"{ccy}{abs(maxl):.2f}" if maxl > -1e5 else "Unlimited")

    fig_p = go.Figure()
    fig_p.add_trace(go.Scatter(x=sr2, y=np.maximum(pnl2, 0), fill="tozeroy",
                                 fillcolor=f"rgba(16,185,129,0.2)",
                                 line=dict(width=0), name="Profit zone", showlegend=False))
    fig_p.add_trace(go.Scatter(x=sr2, y=np.minimum(pnl2, 0), fill="tozeroy",
                                 fillcolor=f"rgba(239,68,68,0.2)",
                                 line=dict(width=0), name="Loss zone", showlegend=False))
    fig_p.add_trace(go.Scatter(x=sr2, y=pnl2, mode="lines", name="P&L",
                                 line=dict(color=PALETTE["primary"], width=3)))
    fig_p.add_hline(y=0.0, line_dash="dash", opacity=0.5)
    fig_p.add_vline(x=float(spot), line_color=PALETTE["warning"], line_dash="dot",
                     annotation_text="Spot")
    for be in bes:
        fig_p.add_vline(x=float(be), line_color=PALETTE["success"], line_dash="dash",
                         annotation_text=f"BE {ccy}{be:.1f}")
    fig_p.update_xaxes(title=f"Spot at Expiry ({ccy})")
    fig_p.update_yaxes(title=f"P&L ({ccy})")
    apply_pro_style(fig_p, f"{sname} — Payoff at Expiry", 480)
    st.plotly_chart(fig_p, use_container_width=True, theme="streamlit")

elif section == "Hedging":
    st.markdown('<div class="qe-section">Delta-Hedge Simulation</div>', unsafe_allow_html=True)

    path = simulate_gbm_path(spot, rate, div_yield, vol_fp, tau, 60, seed=7)
    hlog, fpnl = simulate_delta_hedge(path, strike, rate, div_yield, vol_fp,
                                        tau, option_type, rehedge_n, hedge_cost)
    hc1, hc2, hc3 = st.columns(3)
    hc1.metric("Hedge P&L", f"{ccy}{fpnl:.4f}", "Profit" if fpnl > 0 else "Loss")
    hc2.metric("Premium Received", f"{ccy}{bsm_p:.4f}")
    hc3.metric("Rehedge Every", f"{rehedge_n} step(s)")

    fig_h = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Simulated Spot Path", "Delta Over Time"),
                            vertical_spacing=0.10)
    fig_h.add_trace(go.Scatter(y=hlog["spot"], line=dict(color=PALETTE["primary"], width=2),
                                 fill="tozeroy", fillcolor="rgba(13,148,136,0.1)",
                                 showlegend=False), row=1, col=1)
    fig_h.add_hline(y=float(strike), line_dash="dash", line_color=PALETTE["warning"],
                     annotation_text="Strike", row=1, col=1)
    fig_h.add_trace(go.Scatter(y=hlog["delta"], line=dict(color=PALETTE["success"], width=2),
                                 fill="tozeroy", fillcolor="rgba(16,185,129,0.1)",
                                 showlegend=False), row=2, col=1)
    apply_pro_style(fig_h, "Delta-Hedge Path Simulation", 480, show_legend=False)
    st.plotly_chart(fig_h, use_container_width=True, theme="streamlit")

    # Multi-path distribution
    st.markdown("### 100-Path Hedge P&L Distribution")
    pnls = []
    for s_ in range(100):
        p_ = simulate_gbm_path(spot, rate, div_yield, vol_fp, tau, 60, seed=s_)
        _, pn = simulate_delta_hedge(p_, strike, rate, div_yield, vol_fp,
                                       tau, option_type, rehedge_n, hedge_cost)
        pnls.append(pn)
    parr = np.array(pnls)
    fig_pd = go.Figure()
    fig_pd.add_trace(go.Histogram(x=parr, nbinsx=30,
                                    marker=dict(color=PALETTE["primary"], opacity=0.7)))
    fig_pd.add_vline(x=0.0, line_dash="dash")
    fig_pd.add_vline(x=float(parr.mean()), line_color=PALETTE["warning"], line_dash="dot",
                      annotation_text=f"Mean {ccy}{parr.mean():.2f}")
    fig_pd.update_xaxes(title=f"P&L ({ccy})")
    fig_pd.update_yaxes(title="Frequency")
    apply_pro_style(fig_pd, "Hedge P&L Distribution (100 GBM paths)", 380, show_legend=False)
    st.plotly_chart(fig_pd, use_container_width=True, theme="streamlit")

    dc1, dc2, dc3, dc4 = st.columns(4)
    dc1.metric("Mean", f"{ccy}{parr.mean():.4f}")
    dc2.metric("Std Dev", f"{ccy}{parr.std():.4f}")
    dc3.metric("Best", f"{ccy}{parr.max():.4f}")
    dc4.metric("Worst", f"{ccy}{parr.min():.4f}")

elif section == "Futures":
    st.markdown('<div class="qe-section">Futures & Forward Analysis</div>', unsafe_allow_html=True)

    fc1, fc2, fc3 = st.columns(3)
    fc1.metric("Spot", f"{ccy}{spot:,.2f}")
    fc2.metric("Fair Forward", f"{ccy}{fwd:.2f}")
    fc3.metric("Carry", f"{rate-div_yield:+.2%}",
                "Contango" if rate > div_yield else "Backwardation")

    mkt_fut = st.number_input("Market futures price (optional)", value=0.0,
                                step=0.5, format="%.2f")

    tenors = np.array([1,7,14,30,60,90,120,180,252])/252
    fwds = [float(theoretical_forward_price(spot, rate, div_yield, float(t))) for t in tenors]

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=(tenors*252).astype(int).tolist(), y=fwds,
                                  mode="lines+markers",
                                  line=dict(color=PALETTE["primary"], width=3),
                                  marker=dict(size=10, color=PALETTE["primary"]),
                                  fill="tozeroy", fillcolor="rgba(13,148,136,0.1)"))
    fig_fc.add_hline(y=float(spot), line_dash="dot",
                      annotation_text=f"Spot {ccy}{spot:.2f}")
    if mkt_fut > 0:
        fig_fc.add_hline(y=float(mkt_fut), line_dash="dash", line_color=PALETTE["danger"],
                          annotation_text=f"Market {ccy}{mkt_fut:.2f}")
    fig_fc.update_xaxes(title="Days to Expiry")
    fig_fc.update_yaxes(title=f"Forward Price ({ccy})")
    apply_pro_style(fig_fc, "Cost-of-Carry Forward Curve", 380, show_legend=False)
    st.plotly_chart(fig_fc, use_container_width=True, theme="streamlit")

    ov, on_notes, _ = rec_options(iv, g_vol if not np.isnan(g_vol) else e_vol,
                                     h_vol, trend, strike/spot, int(tau*365), pcr_oi)
    fv_sig, fn_notes, _ = rec_futures(spot, fwd, mkt_fut, rate, div_yield, trend, tau, ccy)

    if is_synth:
        ov, on_notes = "SIMULATED ONLY", ["Live option quotes unavailable; no market-based option signal."]
    st.markdown("### Model-based research signals")
    fv1, fv2 = st.columns(2)
    with fv1:
        st.markdown(f"**📊 Options:** {ov}")
        for n in on_notes:
            st.markdown(f"- {n}")
    with fv2:
        st.markdown(f"**📦 Futures:** {fv_sig}")
        for n in fn_notes:
            st.markdown(f"- {n}")

elif section == "Risk":
    st.markdown('<div class="qe-section">Value-at-Risk & Stress Testing</div>',
                  unsafe_allow_html=True)

    if var_dict:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric(f"Param VaR", f"{ccy}{var_dict['param_var']:,.0f}")
        r2.metric(f"Param CVaR", f"{ccy}{var_dict['param_cvar']:,.0f}")
        r3.metric(f"Hist VaR", f"{ccy}{var_dict['hist_var']:,.0f}")
        r4.metric(f"Hist CVaR", f"{ccy}{var_dict['hist_cvar']:,.0f}")

    st.caption(f"VaR / Expected Shortfall: one-day underlying return exposure, notional {fmt_money(pos_val,ccy,0)}, confidence {var_conf:.0%}.")
    st.subheader("Custom option scenario")
    shock_col, vol_col, time_col = st.columns(3)
    spot_shock = shock_col.slider("Underlying move (%)", -30, 30, 0, key="custom_spot")/100
    vol_shock = vol_col.slider("Volatility shift (percentage points)", -30, 50, 0, key="custom_vol")/100
    elapsed = time_col.slider("Days elapsed", 0, max(1, int(tau*365)), 0, key=f"custom_days_{expiry}")
    new_spot = spot*(1+spot_shock)
    new_vol = max(.0001,vol_fp+vol_shock)
    new_tau = max(0,tau-elapsed/365)
    new_price = bsm_price(new_spot,strike,rate,div_yield,new_vol,new_tau,option_type)
    p1,p2,p3 = st.columns(3)
    p1.metric("Scenario underlying",fmt_money(new_spot,ccy))
    p2.metric("Scenario option price",fmt_money(new_price,ccy,4))
    p3.metric("P&L per option unit",fmt_money(new_price-bsm_p,ccy,4))
    st.caption("BSM repricing of one long option, before fees or contract multiplier. Volatility floor: 0.01%.")

    st.markdown("### Stress Test Scenarios")
    sc_dict = stress_test(spot, strike, rate, div_yield, vol_fp, tau, greeks, option_type)
    srows = [{"Scenario":k, "Approx P&L":round(v["approx_pnl"],4),
                "Exact P&L":round(v["exact_pnl"],4)} for k,v in sc_dict.items()]
    sdf = pd.DataFrame(srows)

    fig_st = go.Figure(go.Bar(
        y=sdf["Scenario"], x=sdf["Exact P&L"], orientation="h",
        marker=dict(color=[PALETTE["success"] if v > 0 else PALETTE["danger"]
                            for v in sdf["Exact P&L"]]),
        text=[f"{ccy}{v:+.2f}" for v in sdf["Exact P&L"]], textposition="outside",
    ))
    fig_st.add_vline(x=0.0, line_dash="dash", opacity=0.5)
    fig_st.update_xaxes(title=f"P&L ({ccy})")
    apply_pro_style(fig_st, "Option P&L Under Stress Scenarios", 480, show_legend=False)
    st.plotly_chart(fig_st, use_container_width=True, theme="streamlit")

    st.dataframe(sdf, use_container_width=True, hide_index=True)

elif section == "Backtest":
    st.markdown('<div class="qe-section">Walk-Forward Backtest</div>', unsafe_allow_html=True)

    bt_thr = st.slider("Vol threshold (%)", 5, 30, 15) / 100
    with st.spinner("Running adaptive backtest..."):
        btdf, note = walk_forward_backtest(hist, vol_threshold=bt_thr)

    st.info(f"📊 {note}")

    if btdf.empty:
        st.warning("Insufficient data. Try a ticker with longer history.")
    else:
        st.dataframe(btdf.style.format({
            "ewma_vol":"{:.2%}","hist_vol":"{:.2%}",
            "realized_vol":"{:.2%}","approx_pnl":"{:.4f}"
        }), use_container_width=True, hide_index=True)

        ps = performance_stats(btdf["approx_pnl"])
        if ps:
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("Sharpe", f"{ps.get('sharpe',0):.2f}"
                       if not np.isnan(ps.get('sharpe',np.nan)) else "N/A")
            b2.metric("Sortino", f"{ps.get('sortino',0):.2f}"
                       if not np.isnan(ps.get('sortino',np.nan)) else "N/A")
            b3.metric("Calmar", f"{ps.get('calmar',0):.2f}"
                       if not np.isnan(ps.get('calmar',np.nan)) else "N/A")
            b4.metric("Max DD", f"{ps.get('max_dd',0):.2%}")
            pv = ps.get("p_value", np.nan)
            b5.metric("Bootstrap p", f"{pv:.3f}" if not np.isnan(pv) else "N/A",
                       "✅ Sig." if not np.isnan(pv) and pv < 0.05 else "❌ Not sig.")

        fig_bt = go.Figure(go.Bar(
            x=[f"W{int(r)}" for r in btdf["window"]],
            y=btdf["approx_pnl"],
            marker=dict(color=[PALETTE["success"] if v > 0 else PALETTE["danger"]
                                 for v in btdf["approx_pnl"]]),
            text=[f"{v:+.4f}" for v in btdf["approx_pnl"]], textposition="outside"
        ))
        fig_bt.add_hline(y=0.0, line_dash="dash", opacity=0.5)
        apply_pro_style(fig_bt, "Walk-Forward P&L by Window", 380, show_legend=False)
        st.plotly_chart(fig_bt, use_container_width=True, theme="streamlit")

        btdf["cum_pnl"] = btdf["approx_pnl"].cumsum()
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=btdf["window"], y=btdf["cum_pnl"], mode="lines+markers",
            line=dict(color=PALETTE["primary"], width=3),
            marker=dict(size=12, color=PALETTE["primary"]),
            fill="tozeroy", fillcolor="rgba(13,148,136,0.15)",
        ))
        fig_cum.add_hline(y=0.0, line_dash="dash", opacity=0.5)
        apply_pro_style(fig_cum, "Cumulative Backtest P&L", 320, show_legend=False)
        st.plotly_chart(fig_cum, use_container_width=True, theme="streamlit")

elif section == "Report":
    st.markdown('<div class="qe-section">Comprehensive Analysis Report</div>',
                  unsafe_allow_html=True)

    ov2, on_notes2, _ = rec_options(iv, g_vol if not np.isnan(g_vol) else e_vol,
                                        h_vol, trend, strike/spot if spot else 1,
                                        int(tau*365), pcr_oi)
    if is_synth:
        ov2, on_notes2 = "SIMULATED — no market option quote", ["Synthetic model output; not an observed market premium or signal."]
    fv2, fn_notes2, _ = rec_futures(spot, fwd, 0.0, rate, div_yield, trend, tau, ccy)

    btdf2, _ = walk_forward_backtest(hist, vol_threshold=0.15)
    ps2 = performance_stats(btdf2["approx_pnl"]) if not btdf2.empty else {}
    sc_dict = stress_test(spot, strike, rate, div_yield, vol_fp, tau, greeks, option_type)

    rd = {
        "ticker": ticker_input, "ccy": ccy, "spot": spot,
        "rate": rate, "div_yield": div_yield, "rate_source":rate_source,"div_source":div_source,
        "strike": strike, "tau": tau, "option_type": option_type,
        "data_source": f"{rt_src} | Options: {opt_src} | Retrieved: {fetch_time} | History: {hist_src} | Rate: {rate_source} | Dividend: {div_source}",
        "pos_val": pos_val, "var_conf": var_conf,
        "volatility": {"hist":h_vol,"ewma":e_vol,"garch":g_vol,
                         "xgb":x_vol,"iv":market_iv,"mfiv":mfiv if not is_synth else np.nan},
        "pricing": {"bsm":bsm_p,"binom":binom_p,"mc":mc_p,"mc_se":mc_err,
                      "mc_paths":n_mc,
                      "heston":heston_p, "merton":merton_p, "market":quote_value},
        "greeks": greeks, "risk": var_dict,
        "futures": {"theoretical":fwd,"carry":rate-div_yield},
        "backtest": {"df":btdf2,"perf_stats":ps2},
        "scenarios": sc_dict,
        "pcr": pcr_oi,
        "opt_verdict": ov2, "fut_verdict": fv2,
        "opt_notes": on_notes2, "fut_notes": fn_notes2,
    }
    rpt = build_professional_report(rd)

    st.download_button("⬇️ Download Full Report (Markdown)",
                        data=rpt.encode("utf-8"),
                        file_name=f"QUANT_EDGE_{ticker_input}_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                        mime="text/markdown", type="primary")

    pricing_df = pd.DataFrame({"Model": ["BSM", "Binomial", "Monte Carlo", "Heston", "Merton"],
                               "Premium": [bsm_p, binom_p, mc_p, heston_p, merton_p]})
    pdf_bytes = build_snapshot_pdf(dashboard_export, pricing_df, greeks, var_dict, rd["data_source"], ccy)
    st.download_button("Download analytics snapshot (.pdf)",pdf_bytes,
                       file_name=f"QUANT_EDGE_{ticker_input}.pdf",mime="application/pdf")
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        dashboard_export.to_excel(writer, sheet_name="Snapshot", index=False)
        pricing_df.to_excel(writer, sheet_name="Pricing", index=False)
        pd.DataFrame([greeks]).to_excel(writer, sheet_name="Greeks", index=False)
        pd.DataFrame([var_dict]).to_excel(writer, sheet_name="Underlying risk", index=False)
        pd.DataFrame(sc_dict).T.to_excel(writer, sheet_name="Stress scenarios")
        btdf2.to_excel(writer, sheet_name="Backtest", index=False)
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
        for ws in writer.sheets.values():
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="0F172A")
                cell.font = Font(color="FFFFFF", bold=True)
            for idx,col in enumerate(ws.columns,1):
                ws.column_dimensions[get_column_letter(idx)].width = min(65,max(14,max(len(str(c.value or "")) for c in col)+3))
    st.download_button("Download analysis workbook (.xlsx)", workbook.getvalue(),
                       file_name=f"QUANT_EDGE_{ticker_input}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with st.expander("View report preview", expanded=True):
        st.markdown(rpt)

    # History is explicit and session-isolated; no automatic report-view writes to shared SQLite.')

    st.info("⚠️ Educational tool only. Not financial advice.")