"""Downloads public data (ECB Data Portal, US Treasury, FRED) into data/raw."""
from pathlib import Path
import io
import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
ECB = "https://data-api.ecb.europa.eu/service/data/{flow}/{key}?format=csvdata&detail=dataonly&startPeriod={start}"
YC = "B.U2.EUR.4F.G_N_A.SV_C_YM."
START = "2016-01-01"
SVENSSON = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
SPOTS = ["SR_3M", "SR_6M", "SR_1Y", "SR_2Y", "SR_3Y", "SR_5Y", "SR_7Y", "SR_10Y", "SR_15Y", "SR_20Y", "SR_30Y"]
HEADERS = {"User-Agent": "dvv-research-study"}


def _get(url):
    r = requests.get(url, headers=HEADERS, timeout=120)
    r.raise_for_status()
    return r.text


def ecb_series(flow, key, start=START):
    txt = _get(ECB.format(flow=flow, key=key, start=start))
    df = pd.read_csv(io.StringIO(txt))
    return df[["TIME_PERIOD", "OBS_VALUE"]].rename(columns={"TIME_PERIOD": "date", "OBS_VALUE": "value"})


def download_all():
    RAW.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in SVENSSON + SPOTS:
        out[name] = ecb_series("YC", YC + name).set_index("date")["value"]
    pd.DataFrame(out).to_csv(RAW / "ecb_yc.csv")
    ecb_series("EST", "B.EU000A2X2A25.WT", "2019-10-01").to_csv(RAW / "estr.csv", index=False)
    ecb_series("FM", "M.U2.EUR.RT.MM.EURIBOR6MD_.HSTA", "2016-01").to_csv(RAW / "euribor6m.csv", index=False)
    ecb_series("EXR", "D.USD.EUR.SP00.A").to_csv(RAW / "eurusd.csv", index=False)
    frames = []
    for y in range(2016, 2027):
        u = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
             f"{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv")
        frames.append(pd.read_csv(io.StringIO(_get(u))))
    pd.concat(frames).to_csv(RAW / "treasury_par.csv", index=False)
    for sid, fn in (("SP500", "sp500.csv"), ("VIXCLS", "vix.csv")):
        (RAW / fn).write_text(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"))
    return sorted(p.name for p in RAW.iterdir())


def load_ecb_yc():
    df = pd.read_csv(RAW / "ecb_yc.csv", index_col=0, parse_dates=True)
    return df.sort_index()


def load_simple(name):
    df = pd.read_csv(RAW / name)
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna().set_index("date")["value"]


def load_treasury():
    df = pd.read_csv(RAW / "treasury_par.csv")
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    return df.drop_duplicates("Date").set_index("Date").sort_index()
