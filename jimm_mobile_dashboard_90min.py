"""
JIMM CLAUDE DASHBOARD - Python / Streamlit version
Run:  pip install streamlit yfinance pandas numpy
      streamlit run jimm_dashboard.py
"""
import numpy as np
import pandas as pd

M_FAST = 0.10
M_SLOW = 0.01
MD_FAST = 48
MD_SLOW = 104
MD_SIG = 36

TZ = "Asia/Kolkata"

SYMBOLS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BSE",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL", "CIPLA",
    "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH",
    "HDFCBANK", "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "ITC",
    "INFY", "INDIGO", "JSWSTEEL", "JIOFIN", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "MAXHEALTH", "NTPC", "NESTLEIND", "ONGC", "POWERGRID",
    "RELIANCE", "SBILIFE", "SHRIRAMFIN", "SBIN", "SUNPHARMA", "TCS",
    "TATACONSUM", "TMPV", "TATASTEEL", "TECHM", "TITAN", "TRENT", "ULTRACEMCO",
]


# ---------------------------------------------------------------- F&O universe
FNO_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
FNO_CACHE = "fno_symbols.csv"          # saved next to this script; you can also edit it by hand
FNO_INDICES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SYMBOL", "UNDERLYING"}


def load_fno_symbols():
    """All stock F&O underlyings, from NSE's lot-size file.
    Order: fresh download -> fno_symbols.csv saved earlier -> None (caller falls back to NIFTY 50)."""
    import io, os
    import requests

    here = os.path.dirname(os.path.abspath(__file__))
    cache = os.path.join(here, FNO_CACHE)
    text = None
    try:
        r = requests.get(FNO_URL, timeout=20, headers={
            "User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*", "Referer": "https://www.nseindia.com/"})
        if r.status_code == 200 and "SYMBOL" in r.text.upper():
            text = r.text
            with open(cache, "w", encoding="utf-8") as f:
                f.write(text)
    except Exception:
        pass
    if text is None and os.path.exists(cache):
        text = open(cache, encoding="utf-8").read()
    if text is None:
        return None
    df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    df.columns = [c.strip().upper() for c in df.columns]
    col = "SYMBOL" if "SYMBOL" in df.columns else df.columns[1]
    syms = [str(s).strip().upper() for s in df[col].dropna()]
    return sorted({s for s in syms if s and s not in FNO_INDICES})


# ---------------------------------------------------------------- signal logic
def ema(s: pd.Series, n: int) -> pd.Series:
    """Pine ta.ema equivalent: recursive EMA seeded from the first value."""
    return s.ewm(span=n, adjust=False).mean()


def mama_fama(src: pd.Series, m_fast: float = M_FAST,
              m_slow: float = M_SLOW) -> tuple[pd.Series, pd.Series]:
    """Port of the exact Ehlers MAMA/FAMA recurrence in the supplied Pine v6."""
    x = src.astype(float).to_numpy()
    size = len(x)
    smooth = np.zeros(size); detrender = np.zeros(size)
    q1 = np.zeros(size); i1 = np.zeros(size)
    jI = np.zeros(size); jQ = np.zeros(size)
    i2 = np.zeros(size); q2 = np.zeros(size)
    re = np.zeros(size); im = np.zeros(size); period = np.zeros(size)
    phase = np.zeros(size); mama = np.zeros(size); fama = np.zeros(size)

    def lag(a, i, n):
        return a[i-n] if i >= n else 0.0

    for i in range(size):
        smooth[i] = (4*x[i] + 3*lag(x,i,1) + 2*lag(x,i,2) + lag(x,i,3)) / 10.0
        k = 0.075 * lag(period,i,1) + 0.54
        detrender[i] = (0.0962*smooth[i] + 0.5769*lag(smooth,i,2)
                        - 0.5769*lag(smooth,i,4) - 0.0962*lag(smooth,i,6)) * k
        q1[i] = (0.0962*detrender[i] + 0.5769*lag(detrender,i,2)
                 - 0.5769*lag(detrender,i,4) - 0.0962*lag(detrender,i,6)) * k
        i1[i] = lag(detrender,i,3)
        jI[i] = (0.0962*i1[i] + 0.5769*lag(i1,i,2)
                 - 0.5769*lag(i1,i,4) - 0.0962*lag(i1,i,6)) * k
        jQ[i] = (0.0962*q1[i] + 0.5769*lag(q1,i,2)
                 - 0.5769*lag(q1,i,4) - 0.0962*lag(q1,i,6)) * k
        i2[i] = 0.2*(i1[i]-jQ[i]) + 0.8*lag(i2,i,1)
        q2[i] = 0.2*(q1[i]+jI[i]) + 0.8*lag(q2,i,1)
        re[i] = 0.2*(i2[i]*lag(i2,i,1) + q2[i]*lag(q2,i,1)) + 0.8*lag(re,i,1)
        im[i] = 0.2*(i2[i]*lag(q2,i,1) - q2[i]*lag(i2,i,1)) + 0.8*lag(im,i,1)

        p = 2*np.pi/np.arctan(im[i]/re[i]) if im[i] != 0 and re[i] != 0 else 0.0
        prev_period = lag(period,i,1)
        p = min(p, 1.5*prev_period)
        p = max(p, 0.67*prev_period)
        p = max(6.0, min(50.0, p))
        period[i] = 0.2*p + 0.8*prev_period
        phase[i] = np.arctan(q1[i]/i1[i])*180/np.pi if i1[i] != 0 else 0.0
        delta_phase = max((lag(phase,i,1) - phase[i]), 1.0)
        alpha = max(m_fast/delta_phase, m_slow)
        prev_mama = lag(mama,i,1) if i > 0 else x[i]
        prev_fama = lag(fama,i,1) if i > 0 else x[i]
        mama[i] = alpha*x[i] + (1-alpha)*prev_mama
        fama[i] = 0.5*alpha*mama[i] + (1-0.5*alpha)*prev_fama
    return pd.Series(mama, index=src.index), pd.Series(fama, index=src.index)


def jimm_components(close: pd.Series, high: pd.Series | None = None,
                    low: pd.Series | None = None) -> pd.DataFrame:
    """Exact indicator components and state machine from the user's Pine script.

    Pine uses hl2 for MAMA/FAMA, so callers should provide high/low. If only
    close is available, hl2 is unavailable and close is used as a flagged fallback.
    """
    close = close.astype(float)
    src = (high.astype(float) + low.astype(float)) / 2.0 if high is not None and low is not None else close
    icl, ibl, jline = ema(close, 40), ema(close, 120), ema(close, 200)
    mama, fama = mama_fama(src)
    macd_line = ema(close, MD_FAST) - ema(close, MD_SLOW)
    macd_signal = ema(macd_line, MD_SIG)

    above_all = (close > icl) & (close > ibl) & (close > jline)
    below_all = (close < icl) & (close < ibl) & (close < jline)
    long_entry = above_all & (mama > fama) & (macd_line > 0)
    short_entry = below_all & (mama < fama) & (macd_line < 0)
    long_exit = below_all
    short_exit = above_all

    pos = np.zeros(len(close), dtype=np.int8)
    state = 0
    for i in range(len(close)):
        if state == 1 and bool(long_exit.iloc[i]):
            state = 0
        elif state == -1 and bool(short_exit.iloc[i]):
            state = 0
        if state == 0:
            if bool(long_entry.iloc[i]):
                state = 1
            elif bool(short_entry.iloc[i]):
                state = -1
        pos[i] = state

    return pd.DataFrame({
        "close": close, "icl40": icl, "ibl120": ibl, "jLine200": jline,
        "mama": mama, "fama": fama, "macd": macd_line,
        "macd_signal": macd_signal, "aboveAll": above_all,
        "belowAll": below_all, "longEntry": long_entry,
        "shortEntry": short_entry, "longExit": long_exit,
        "shortExit": short_exit, "pos": pos,
        "SIGNAL": pos,
    }, index=close.index)


def jimm_signal(close: pd.Series, high: pd.Series | None = None,
                low: pd.Series | None = None) -> pd.Series:
    """+1 green dot, -1 red dot, 0 no dot, using Pine's persistent pos state."""
    return jimm_components(close, high, low)["SIGNAL"].astype(float)


def signal_components(close: pd.Series, high: pd.Series | None = None,
                      low: pd.Series | None = None) -> pd.DataFrame:
    """All values behind the JIMM signal for TradingView comparison."""
    return jimm_components(close, high, low).tail(6).round(6)

def resample_ohlc(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV using NSE session anchor; preserve hl2 for MAMA."""
    agg = {}
    for col, how in (("Open", "first"), ("High", "max"), ("Low", "min"), ("Close", "last"), ("Volume", "sum")):
        if col in frame.columns:
            agg[col] = how
    return frame.resample(rule, origin="start_day", offset="9h15min").agg(agg).dropna(subset=["Close"])


def frame_signal(frame: pd.DataFrame) -> pd.Series:
    return jimm_signal(frame["Close"], frame.get("High"), frame.get("Low"))


def htf_signal(df5: pd.DataFrame, minutes: int) -> pd.Series:
    """Build a higher timeframe from 5m OHLC candles and evaluate completed bars."""
    higher = resample_ohlc(df5, f"{minutes}min")
    return align_to(frame_signal(higher), df5.index)


def signal_components(close: pd.Series, high: pd.Series | None = None,
                      low: pd.Series | None = None) -> pd.DataFrame:
    """All values behind the JIMM signal for TradingView comparison."""
    return jimm_components(close, high, low).tail(6).round(6)


def align_to(s: pd.Series, idx) -> pd.Series:
    """Map only completed higher-timeframe candles to lower-timeframe rows."""
    return s.shift(1).reindex(idx, method="ffill")


TF_ORDER = ["1D", "4H", "90M", "1H", "15M", "5M"]


def make_4h(frame60: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly OHLC into NSE-session-anchored 4H candles."""
    return resample_ohlc(frame60, "4h")


def all_signals(df5, df60, df1d) -> dict:
    """Signal series (on the 5m index) for every timeframe."""
    idx = df5.index
    out = {"5M": frame_signal(df5), "15M": htf_signal(df5, 15),
           "90M": htf_signal(df5, 90)}
    has60 = df60 is not None and len(df60.dropna(subset=["Close"])) > 0
    if has60:
        valid60 = df60.dropna(subset=["Close"])
        out["1H"] = align_to(frame_signal(valid60), idx)
        out["4H"] = align_to(frame_signal(make_4h(valid60)), idx)
    else:
        out["1H"] = htf_signal(df5, 60)
        out["4H"] = htf_signal(df5, 240)
    if df1d is not None and len(df1d.dropna(subset=["Close"])) > 0:
        valid1d = df1d.dropna(subset=["Close"])
        out["1D"] = align_to(frame_signal(valid1d), idx)
    else:
        out["1D"] = pd.Series(np.nan, index=idx)
    return out

def analyse_symbol(df5, df60=None, df1d=None, tfs=("1H", "15M", "5M")) -> dict | None:
    df5 = df5.dropna(subset=["Close"])
    if len(df5) < 50:
        return None
    sig = all_signals(df5, df60, df1d)
    tfs = [x for x in TF_ORDER if x in tfs]

    strong = pd.Series(0.0, index=df5.index)
    ok = pd.concat([sig[x].notna() for x in tfs], axis=1).all(axis=1)
    strong[ok & pd.concat([sig[x] == 1 for x in tfs], axis=1).all(axis=1)] = 1.0
    strong[ok & pd.concat([sig[x] == -1 for x in tfs], axis=1).all(axis=1)] = -1.0

    changed = (strong != 0) & (strong != strong.shift(1).fillna(0))
    last_dir, last_time, prev_dir, prev_time = 0, None, 0, None
    ev = strong.index[changed]
    if len(ev) >= 1:
        last_time = ev[-1]
        last_dir = int(strong[last_time])
    if len(ev) >= 2:                      # the signal (dot) just before the last one
        prev_time = ev[-2]
        prev_dir = int(strong[prev_time])

    today = df5.index[-1].date()
    prev = df5[df5.index.date < today]["Close"]
    prev_close = prev.iloc[-1] if len(prev) else np.nan
    price = df5["Close"].iloc[-1]

    def v(x):
        x = x.iloc[-1]
        return None if pd.isna(x) else int(x)

    return dict(
        price=price,
        change=(price - prev_close) / prev_close * 100 if prev_close else np.nan,
        sigs={k: v(s) for k, s in sig.items()},
        last_dir=last_dir, last_time=last_time,
        prev_dir=prev_dir, prev_time=prev_time,
    )


# ---------------------------------------------------------------- data + table
def fetch_all(symbols):
    """5m (59 days), 1H (700 days) and 1D (5 years) candles from Yahoo Finance.
    Returns ({sym: 5m}, {sym: 1H}, {sym: 1D}). 4H is built from 1H.
    Long history is needed because EMA 200 / slow M need hundreds of bars to settle."""
    import yfinance as yf

    def clean(frame, t):
        d = frame[t].dropna(how="all")
        d.index = d.index.tz_convert(TZ) if d.index.tz else d.index.tz_localize("UTC").tz_convert(TZ)
        return d

    def clean_daily(frame, t):
        d = frame[t].dropna(how="all")
        i = pd.DatetimeIndex(d.index)
        i = i.tz_convert(TZ) if i.tz else i.tz_localize(TZ)
        d.index = i.normalize()
        return d

    out5, out60, out1d = {}, {}, {}
    CHUNK = 40
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tickers = [s + ".NS" for s in part]
        try:
            raw = yf.download(tickers, period="59d", interval="5m", group_by="ticker",
                              threads=True, progress=False, auto_adjust=False)
            raw60 = yf.download(tickers, period="700d", interval="1h", group_by="ticker",
                                threads=True, progress=False, auto_adjust=False)
            raw1d = yf.download(tickers, period="5y", interval="1d", group_by="ticker",
                                threads=True, progress=False, auto_adjust=False)
        except Exception:
            continue
        for s, tk in zip(part, tickers):
            try:
                out5[s] = clean(raw, tk)
            except Exception:
                continue
            try:
                out60[s] = clean(raw60, tk)
            except Exception:
                pass
            try:
                out1d[s] = clean_daily(raw1d, tk)
            except Exception:
                pass
    return out5, out60, out1d


def label(s):
    return "NO DATA" if s is None else {1: "BUY", -1: "SELL", 0: "NEUTRAL"}[s]


def build_table(data, data60=None, data1d=None, tfs=("1H", "15M", "5M")) -> pd.DataFrame:
    tfs = [x for x in TF_ORDER if x in tfs]
    n = len(tfs)
    rows = []
    for sym, df in data.items():
        r = analyse_symbol(df, (data60 or {}).get(sym), (data1d or {}).get(sym), tfs)
        if r is None:
            continue
        vals = [r["sigs"][x] for x in tfs]
        score = sum(x or 0 for x in vals)
        valid = sum(x is not None for x in vals)
        if valid == 0:
            overall = "NO DATA"
        elif score == n:
            overall = "STRONG BUY"
        elif score == -n:
            overall = "STRONG SELL"
        elif score > 0 and score / n >= 0.6:
            overall = "BULLISH"
        elif score < 0 and -score / n >= 0.6:
            overall = "BEARISH"
        elif score == 0:
            overall = "NEUTRAL"
        else:
            overall = "MIXED"
        lt = r["last_time"]
        row = {"STOCK": sym, "PRICE": round(r["price"], 2),
               "CHANGE %": None if pd.isna(r["change"]) else round(r["change"], 2)}
        for x in TF_ORDER:   # unselected timeframes are shown in (brackets) and not counted
            lab = label(r["sigs"][x])
            row[x] = lab if x in tfs else f"({lab})"
        row.update({
            "OVERALL": overall,
            "LAST SIGNAL": {1: "STRONG BUY", -1: "STRONG SELL", 0: "—"}[r["last_dir"]],
            "SIGNAL DATE": lt.strftime("%d-%m-%Y") if lt is not None else "—",
            "SIGNAL TIME": lt.strftime("%H:%M") if lt is not None else "—",
            "PREV SIGNAL": {1: "STRONG BUY", -1: "STRONG SELL", 0: "—"}[r["prev_dir"]],
            "PREV DATE": r["prev_time"].strftime("%d-%m-%Y %H:%M") if r["prev_time"] is not None else "—",
            "_flip": r["last_dir"] != 0 and r["prev_dir"] != 0 and r["last_dir"] != r["prev_dir"],
            "_score": score, "_strong": abs(score) == n and valid == n,
            "_ts": lt.timestamp() if lt is not None else 0,
        })
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["_ts", "_score"], ascending=False).reset_index(drop=True)


def apply_filter(df, mode, flip_only=False):
    if df.empty:
        return df
    if flip_only:   # last signal is the opposite colour of the signal before it
        df = df[df["_flip"]]
    if mode == "ALL":
        return df
    if mode == "BUY ONLY":
        return df[df["_score"] > 0]
    if mode == "SELL ONLY":
        return df[df["_score"] < 0]
    return df[df["_strong"]]


def style(df):
    def cell(v):
        if isinstance(v, str) and v.startswith("("):      # timeframe not counted
            return "color:#6b7480"
        if v in ("BUY", "STRONG BUY", "BULLISH"):
            return "background-color:#0f4b37;color:#00e68c"
        if v in ("SELL", "STRONG SELL", "BEARISH"):
            return "background-color:#692329;color:#ff555f"
        return ""

    def chg(v):
        if pd.isna(v):
            return ""
        return "color:#00e68c" if v > 0 else "color:#ff555f" if v < 0 else ""

    show = df.drop(columns=["_score", "_strong", "_ts", "_flip"])
    return (show.style
            .map(cell, subset=TF_ORDER + ["OVERALL", "LAST SIGNAL", "PREV SIGNAL"])
            .map(chg, subset=["CHANGE %"])
            .format({"PRICE": "{:.2f}", "CHANGE %": "{:.2f}%"}, na_rep="—"))


# ---------------------------------------------------------------- UI
def run_app():
    import streamlit as st

    st.set_page_config(page_title="JIMM 50 Stocks", page_icon="📈", layout="wide")
    st.markdown("""
    <style>
      .block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1200px;}
      .jimm-card {border:1px solid rgba(128,128,128,.28); border-radius:14px; padding:13px 14px; margin:5px 0 10px 0;}
      .jimm-name {font-size:1.08rem; font-weight:750; margin-bottom:4px;}
      .jimm-price {font-size:.9rem; opacity:.8; margin-bottom:10px;}
      .jimm-row {display:flex; gap:7px; flex-wrap:wrap;}
      .jimm-pill {padding:5px 9px; border-radius:8px; font-size:.82rem; font-weight:700; background:#343a40; color:white;}
      .jimm-buy {background:#0f5132;color:#d1fae5;}
      .jimm-sell {background:#842029;color:#ffe1e3;}
      .jimm-neutral {background:#495057;color:#f8f9fa;}
      .jimm-strong {font-size:.78rem; font-weight:800; margin-top:9px;}
      @media (max-width: 640px) {.block-container {padding-left: .7rem; padding-right: .7rem;} h1 {font-size:1.55rem !important;}}
    </style>
    """, unsafe_allow_html=True)

    st.title("📈 JIMM 50 Stocks Dashboard")
    st.caption("Multi-timeframe signals | Yahoo Finance data | Mobile-friendly view")

    with st.container(border=True):
        c0, c1 = st.columns([1, 1])
        universe = c0.selectbox("Stock Universe", ["NIFTY 50", "ALL F&O"])
        mode = c1.selectbox("Signal Filter", ["ALL", "BUY ONLY", "SELL ONLY", "STRONG ONLY"])
        tfs = st.multiselect("Timeframes", TF_ORDER, default=["1D", "4H", "1H"],
                             help="Selected timeframes are used to calculate the overall signal.")
        c2, c3 = st.columns([1, 1])
        flip_only = c2.checkbox("Only reversal signals", value=False)
        refresh_now = c3.button("🔄 Refresh data", use_container_width=True)
        if refresh_now:
            st.cache_data.clear()
            st.rerun()

    if not tfs:
        st.warning("Kam se kam ek timeframe chunein.")
        return
    tfs = [x for x in TF_ORDER if x in tfs]

    @st.cache_data(ttl=3600, show_spinner=False)
    def fno_list():
        return load_fno_symbols()

    symbols = SYMBOLS
    if universe == "ALL F&O":
        fno = fno_list()
        if fno:
            symbols = fno
        else:
            st.warning("NSE F&O list nahi mili. NIFTY 50 dikhaya ja raha hai.")

    ttl = 300 if len(symbols) > 60 else 60

    @st.cache_data(ttl=ttl, show_spinner="Market data load ho raha hai. Pehli baar kuch minute lag sakte hain...")
    def load_data(syms):
        return fetch_all(list(syms))

    @st.cache_data(ttl=ttl, show_spinner=False)
    def make_table(syms, tf_sel):
        d5_, d60_, d1d_ = load_data(syms)
        return build_table(d5_, d60_, d1d_, tf_sel)

    syms_t = tuple(symbols)
    table = make_table(syms_t, tuple(tfs))
    d5, d60, d1d = load_data(syms_t)
    if table.empty:
        st.warning("Yahoo Finance se data nahi mila. Thodi der baad refresh karein.")
        return

    view = apply_filter(table, mode, flip_only).copy()
    st.caption(f"Showing {len(view)} of {len(symbols)} stocks · Selected: {', '.join(tfs)}")
    if view.empty:
        st.info("Is filter mein koi stock match nahi hua.")
        return

    search = st.text_input("🔎 Search stock", placeholder="e.g. RELIANCE, HDFCBANK")
    if search.strip():
        view = view[view["STOCK"].str.contains(search.strip().upper(), na=False)]

    # Summary counts
    buys = int(view["OVERALL"].isin(["BULLISH", "STRONG BUY"]).sum())
    sells = int(view["OVERALL"].isin(["BEARISH", "STRONG SELL"]).sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Stocks", len(view))
    m2.metric("Bullish", buys)
    m3.metric("Bearish", sells)

    def pill(label_text):
        cls = "jimm-buy" if label_text in ("BUY", "STRONG BUY", "BULLISH") else (
            "jimm-sell" if label_text in ("SELL", "STRONG SELL", "BEARISH") else "jimm-neutral")
        return f'<span class="jimm-pill {cls}">{label_text}</span>'

    st.subheader("Stock signals")
    # Two columns on wide screens; Streamlit stacks naturally on narrow screens.
    for start in range(0, len(view), 2):
        cols = st.columns(2)
        for offset in range(2):
            pos = start + offset
            if pos >= len(view):
                continue
            row = view.iloc[pos]
            with cols[offset]:
                price = row.get("PRICE", float("nan"))
                change = row.get("CHANGE %", float("nan"))
                change_txt = "—" if pd.isna(change) else f"{change:+.2f}%"
                signal_html = "".join(
                    f'<span class="jimm-pill">{tf}: {row[tf]}</span>' for tf in tfs
                )
                overall_html = pill(str(row["OVERALL"]))
                st.markdown(
                    f'<div class="jimm-card"><div class="jimm-name">{row["STOCK"]}</div>'
                    f'<div class="jimm-price">₹{price:,.2f} &nbsp; {change_txt}</div>'
                    f'<div class="jimm-row">{signal_html}</div>'
                    f'<div class="jimm-strong">OVERALL &nbsp; {overall_html}</div>'
                    f'<div style="font-size:.76rem;opacity:.7;margin-top:7px">'
                    f'Last: {row["LAST SIGNAL"]} · {row["SIGNAL DATE"]} {row["SIGNAL TIME"]}</div></div>',
                    unsafe_allow_html=True)

    st.divider()
    st.caption("Data: Yahoo Finance via yfinance. Cache: 1 minute (NIFTY 50) / 5 minutes (larger F&O list). "
               "Yahoo Finance data may be delayed, incomplete or rate-limited; do not assume exchange-grade real-time data.")
    st.caption(f"Data received: 5m={len(d5)}/{len(symbols)} · 1H={len(d60)}/{len(symbols)} · 1D={len(d1d)}/{len(symbols)} stocks.")

    with st.expander("🔍 Debug: compare with TradingView"):
        sym = st.selectbox("Stock", symbols, index=symbols.index("HINDALCO") if "HINDALCO" in symbols else 0)
        dtf = st.radio("Timeframe", ["1D", "4H", "90M", "1H"], horizontal=True)
        if dtf == "1D":
            h = d1d.get(sym)
            frame = h.dropna(subset=["Close"]) if h is not None else pd.DataFrame()
        elif dtf == "90M":
            h = d5.get(sym)
            frame = resample_ohlc(h.dropna(subset=["Close"]), "90min") if h is not None else pd.DataFrame()
        else:
            h = d60.get(sym)
            frame = h.dropna(subset=["Close"]) if h is not None else pd.DataFrame()
            if dtf == "4H" and not frame.empty:
                frame = make_4h(frame)
        if frame.empty:
            st.error(f"Is stock ka {dtf} data nahi mila.")
        else:
            st.write(f"{dtf} candles: {len(frame)} | Last candle: {frame.index[-1]}")
            st.dataframe(signal_components(frame["Close"], frame.get("High"), frame.get("Low")), use_container_width=True)


if __name__ == "__main__":
    run_app()
