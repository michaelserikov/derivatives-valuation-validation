import sys, pathlib, json, datetime as dt
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from dvv import data, curves, market

mk = market.load_market()
res = mk.summary()
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "valuation_date.json").write_text(json.dumps({"valuation_date": str(mk.valuation_date)}))
(ROOT / "results" / "curves.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
