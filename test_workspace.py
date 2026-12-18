"""Deterministic UI tests. Fixture quotes are injected only in the test script."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
import pytest

SOURCE = (Path(__file__).resolve().parents[1] / "app.py").read_text()
FIXTURE = """
def get_spot_and_history(ticker, *args):
    if ticker == 'MISSING':
        return None, None, None
    rng = np.random.default_rng(7)
    idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=550, freq='B')
    close = 100*np.exp(np.cumsum(rng.normal(.0003,.012,len(idx))))
    hist = pd.DataFrame({'Close':close, 'Open':close*.997, 'High':close*1.01,
                         'Low':close*.99, 'Volume':rng.integers(1000,10000,len(idx))},index=idx)
    hist['log_return'] = np.log(hist.Close/hist.Close.shift())
    return float(close[-1]),hist,'Test history fixture'
def get_realtime_spot(ticker,*args):
    return get_spot_and_history(ticker)[0], 'Test quote fixture'
def get_security_metadata(ticker):
    return {"currency":"GBP" if ticker=="MANUAL" else "INR" if ticker.endswith(".NS") else "USD","exchange":"NSE" if ticker.endswith(".NS") else "NASDAQ",
            "sector":"Test sector","name":ticker,"dividend_info":{} if ticker=="MANUAL" else {"trailingAnnualDividendRate":1.0}}
def get_benchmark(currency):
    if currency=="GBP":
        return {"rate":None,"currency":currency,"date":None,"source":"Manual only","url":None}
    if currency=="INR":
        return {"rate":.061342,"currency":currency,"date":"2026-12-16","source":"Test INR benchmark","url":None}
    return {"rate":.04,"currency":currency,"date":"2026-12-16","source":"Test USD benchmark","url":None}
def search_ticker_live(query):
    return [(query.upper(), query.upper())]
def get_options_data(ticker,*args):
    if ticker == 'SYNTH':
        return None,None,'Synthetic (BSM)',True,['Test missing chain'],None
    spot = get_spot_and_history(ticker)[0]
    exps,chain = _synthetic_chain(spot,.04,.01,.23)
    return exps,chain,'Test options fixture',False,['Test fixture chain'],None

"""
def launch():
    script = SOURCE.replace("# Search lives in the main workspace", FIXTURE + "\n# Search lives in the main workspace", 1)
    script = script.replace('DB_PATH = Path("quant_edge.db")', 'import tempfile\nDB_PATH = Path(tempfile.mkdtemp()) / "test_quant_edge.db"', 1)
    at = AppTest.from_string(script, default_timeout=90).run()
    assert not at.exception, at.exception
    for item in at.checkbox:
        if item.label in ("Heston stochastic vol (on demand)","XGBoost vol forecast"):
            item.set_value(False)
    at.run()
    assert not at.exception
    return at

def click(at,key):
    at.button(key=key).click().run(timeout=90)
    assert not at.exception, at.exception
    return at

def test_landing_and_card_navigation():
    at=launch()
    assert any("Research workspace" in t.value for t in at.title)
    click(at,"quick_RELIANCE.NS")
    assert {"Underlying price","Market implied vol","Historical vol"}.issubset({m.label for m in at.metric})
    assert at.session_state["qe_snapshot"]["ticker"]=="RELIANCE.NS"
    assert at.session_state["qe_snapshot"]["opt_src"]=="Test options fixture"
    fetched=at.session_state["qe_snapshot"]["fetched_at"]
    for key,target in (("card_data","Data Monitor"),("card_pricing","Pricing & Volatility"),
                       ("card_vol","Forecasting"),("card_risk","Risk")):
        click(at,key)
        assert at.session_state["qe_section"]==target
        assert at.session_state["qe_snapshot"]["fetched_at"]==fetched
        click(at,"nav_Overview")
    click(at,"save_current")
    assert len(at.session_state["qe_watchlist"])==1
    click(at,"save_current")
    assert at.session_state["qe_watchlist"]==[]
    click(at,"nav_Option Chain")
    assert len(at.dataframe)>0
    click(at,"nav_Greeks")
    click(at,"nav_Portfolio Greeks")
    click(at,"FormSubmitter:portfolio_form_RELIANCE.NS-Add modelled leg")
    assert any(m.label=="Net delta" for m in at.metric)
    click(at,"nav_History")
    click(at,"history_save")
    assert len(at.session_state["qe_history"])==1
    click(at,"nav_Compare")
    at.text_input(key="comparison_symbols").set_value("AAPL").run()
    click(at,"FormSubmitter:compare_form-Fetch comparison")
    assert len(at.session_state["qe_compare"])==2
    click(at,"nav_Volatility Surface")
    at.radio(key="surface_view").set_value("3D surface").run()
    assert not at.exception
    click(at,"nav_Strategies")
    click(at,"nav_Futures")
    click(at,"nav_Backtest")
    click(at,"nav_Report")

def test_synthetic_and_missing_data():
    at=launch()
    at.text_input(key="main_search").set_value("SYNTH").run()
    click(at,"qe_analyse")
    assert at.session_state["qe_snapshot"]["is_synth"] is True
    assert any("MODEL SCENARIO" in w.value for w in at.markdown)
    assert next(m for m in at.metric if m.label=="Market implied vol").value=="N/A"
    click(at,"nav_Option Chain")
    assert len(at.dataframe)>0
    at.text_input(key="main_search").set_value("MISSING").run()
    click(at,"qe_analyse")
    assert at.session_state["qe_snapshot"] is None
    assert any("No usable price history" in e.value for e in at.error)

def test_missing_currency_rate_requires_input():
    at=launch()
    at.text_input(key="main_search").set_value("MANUAL").run()
    click(at,"qe_analyse")
    assert any("verified benchmark is unavailable" in w.value for w in at.warning)
    assert next(m for m in at.metric if m.label=="Market implied vol").value=="N/A"
    at.number_input(key="qe_rate_MANUAL_quoted_manual").set_value(4.2).run()
    assert not at.exception
    click(at,"nav_Data Monitor")
    assert any("Assumed zero" in str(v) for df in at.dataframe for v in df.value.to_numpy().ravel())
