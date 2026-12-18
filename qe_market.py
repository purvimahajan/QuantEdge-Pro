"""Source-aware rate and dividend reference helpers. No silent cross-currency defaults."""
from datetime import date, datetime
from urllib.parse import urljoin, urlparse
import math
import re
import requests
from bs4 import BeautifulSoup

RBI_LIST = "https://www.rbi.org.in/scripts/FS_PressRelease.aspx?fn=2757"
# Verified release supplied as a dated fallback, never labelled as a live observation.
RBI_REFERENCE = {
    "rate": 0.061342, "currency": "INR", "date": "2026-12-16",
    "source": "RBI 91-day T-bill auction cut-off (bundled dated reference)",
    "url": "https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=64204",
}

def finite_number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def currency_from_metadata(ticker, info):
    if ticker.endswith((".NS", ".BO")) or ticker in ("^NSEI","^NSEBANK","^BSESN"):
        return "INR"
    # financialCurrency is accounting currency, not necessarily quote currency.
    code = info.get("currency") if info else None
    if code in ("GBp", "GBX"):
        return "GBp"
    return str(code).upper() if code else "UNKNOWN"

def dividend_reference(info, spot):
    """Use trailing annual cash dividend divided by spot; zero is a genuine observed value."""
    if not info:
        return {"yield": None, "source": "Dividend information unavailable"}
    amount = finite_number(info.get("trailingAnnualDividendRate"))
    if amount is not None and amount >= 0 and spot > 0:
        return {"yield": amount/spot, "source":"Yahoo Finance trailing annual dividend rate / quote"}
    # Prefer the cash amount rather than Yahoo's dividendYield field, whose units
    # have varied between API versions; a returned explicit zero is unambiguous.
    if finite_number(info.get("dividendYield")) == 0:
        return {"yield":0.0,"source":"Yahoo Finance explicitly reported zero dividend yield"}
    return {"yield":None,"source":"Trailing dividend amount unavailable; manual assumption required or explicitly assumed zero"}

def parse_rbi_auction(page, url):
    soup = BeautifulSoup(page,"html.parser")
    text = soup.get_text(" ",strip=True)
    date_match = re.search(r"Date\s*:\s*([A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})",text)
    if not date_match or not re.search(r"91.Day.*?182.Day.*?364.Day.*?T.Bill Auction Result",text,re.I):
        return None
    published = None
    for fmt in ("%b %d, %Y","%B %d, %Y"):
        try:
            published = datetime.strptime(date_match[1],fmt).date()
            break
        except ValueError:
            pass
    if not published:
        return None
    for row in soup.find_all("tr"):
        cells = row.find_all(["td","th"],recursive=False)
        if len(cells)>=4 and "cut-off" in cells[0].get_text(" ",strip=True).lower():
            first = cells[1].get_text(" ",strip=True)
            m = re.search(r"YTM\s*:\s*(-?\d+(?:\.\d+)?)\s*%", first,re.I)
            if m:
                rate=float(m[1])/100
                if -.05 < rate < .30:
                    return {"rate":rate,"currency":"INR","date":published.isoformat(),
                            "source":"RBI 91-day T-bill auction cut-off","url":url}
                break
    # Text-only rendering fallback: match first column only, never select 182/364-day yields.
    m = re.search(r"implicit yield at cut.off price\s+([\d.]+)\s*\(YTM:\s*(-?\d+(?:\.\d+)?)\s*%\)",text,re.I)
    if m and -.05 < float(m[2])/100 < .30:
        return {"rate":float(m[2])/100,"currency":"INR","date":published.isoformat(),
                "source":"RBI 91-day T-bill auction cut-off","url":url}
    return None

def inr_rate_reference(today=None, session=requests):
    today=today or date.today()
    refs=[]
    try:
        response=session.get(RBI_LIST,timeout=6,headers={"User-Agent":"QuantEdge Research / source lookup"})
        response.raise_for_status()
        soup=BeautifulSoup(response.text,"html.parser")
        links=[]
        for a in soup.find_all("a",href=True):
            name=a.get_text(" ",strip=True)
            if re.search(r"91.Day.*?182.Day.*?364.Day.*?T.Bill Auction Result.*?Cut.off",name,re.I):
                link=urljoin(RBI_LIST,a["href"])
                host=urlparse(link).hostname
                if host in ("rbi.org.in","www.rbi.org.in") and link not in links:
                    links.append(link)
        for link in links[:3]:
            try:
                r=session.get(link,timeout=6); r.raise_for_status()
                item=parse_rbi_auction(r.text,link)
                if item: refs.append(item)
            except (requests.RequestException,ValueError):
                continue
    except (requests.RequestException,ValueError):
        pass
    # Do not use a future reference if the local machine date predates this release.
    refs.append(RBI_REFERENCE.copy())
    eligible=[r for r in refs if 0 <= (today-date.fromisoformat(r["date"])).days <= 45]
    if eligible:
        return sorted(eligible,key=lambda r:r["date"],reverse=True)[0]
    return {"rate":None,"currency":"INR","date":None,"source":"No recent verified RBI auction observation; enter INR rate manually","url":RBI_LIST}
