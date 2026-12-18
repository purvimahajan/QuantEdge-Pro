"""Pure unit tests for data-source parsers and real/simulated data separation."""
from datetime import date
from qe_market import currency_from_metadata, dividend_reference, parse_rbi_auction, inr_rate_reference
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
from qe_market import finite_number
import pytest

RBI_HTML="""<html><body>Date : Dec 16, 2026
<h1>91-Day, 182-Day and 364-Day T-Bill Auction Result: Cut-off</h1>
<table><tr><td>Cut-off Price and Implicit Yield at Cut-Off Price</td>
<td>98.4937 (YTM: 6.1342%)</td><td>96.7952 (YTM: 6.6400%)</td>
<td>93.7106 (YTM: 6.7300%)</td></tr></table></body></html>"""

def test_source_aware_rates_and_dividends():
    result=parse_rbi_auction(RBI_HTML,"https://www.rbi.org.in/example")
    assert result["currency"]=="INR" and result["date"]=="2026-12-16"
    assert result["rate"]==pytest.approx(.061342)
    assert currency_from_metadata("ADANIPOWER.NS",{"currency":"USD"})=="INR"
    assert currency_from_metadata("VOD.L",{"currency":"GBp"})=="GBp"
    assert currency_from_metadata("FAKE",{"financialCurrency":"USD"})=="UNKNOWN"
    assert dividend_reference({"trailingAnnualDividendRate":0},100)["yield"]==0
    assert dividend_reference({},100)["yield"] is None
    assert dividend_reference({"trailingAnnualDividendRate":2},100)["yield"]==.02
    assert dividend_reference({"dividendYield":3.4},100)["yield"] is None

def test_rbi_fallback_is_date_bounded():
    import requests
    class Offline:
        @staticmethod
        def get(*a,**k): raise requests.ConnectionError()
    assert inr_rate_reference(date(2026,12,18),Offline)["rate"]==pytest.approx(.061342)
    assert inr_rate_reference(date(2027,3,1),Offline)["rate"] is None
    assert inr_rate_reference(date(2026,11,1),Offline)["rate"] is None

def test_nse_parser_retains_observed_contracts_and_missing_values():
    module=ast.parse((Path(__file__).parents[1]/"app.py").read_text())
    names={"_standardise_chain","_nse_expiry","_parse_nse_chain"}
    tree=ast.Module(body=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
    env={"np":np,"pd":pd,"datetime":datetime,"date":date,"finite_number":finite_number}
    exec(compile(tree,"parser","exec"),env)
    from datetime import timedelta
    exp=(date.today()+timedelta(days=20)).strftime("%d-%b-%Y")
    data={"records":{"underlyingValue":189.8,"data":[
      {"strikePrice":190,"expiryDate":exp,"CE":{"underlying":"ADANIPOWER","lastPrice":4,"bidPrice":3.8,"askPrice":4.2,"openInterest":50},
       "PE":{"underlying":"ADANIPOWER","lastPrice":3}},
      {"strikePrice":200,"expiryDate":exp,"CE":{"underlying":"WRONG","lastPrice":1}}]}}
    chains,spot=env["_parse_nse_chain"](data,"ADANIPOWER",exp)
    df=next(iter(chains.values()))
    assert len(df)==2 and spot==189.8
    assert df.loc[df.type=="call","mid_price"].iloc[0]==4
    assert df.loc[df.type=="put","mid_price"].iloc[0]==3
    assert df.loc[df.type=="put","openInterest"].isna().all()
    assert df["volume"].isna().all()
