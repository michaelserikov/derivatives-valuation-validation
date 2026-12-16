from _common import *
from dvv import market, excel
import pathlib
mk = market.load_market()
path = ROOT / "excel" / "pricing_check.xlsx"
keys, expected = excel.build(mk, path)
calc = excel.recalc(path, keys)
rows = []
for k, v in expected.items():
    c = calc.get(k)
    rel = abs(c - v) / abs(v) if c is not None else None
    rows.append({"item": k, "python": v, "excel_formula_recalculated": c, "rel_diff": rel, "passed": c is not None and rel < 1e-6})
save("excel_check.json", {"engine": "formulas (Python library), not Excel or LibreOffice", "rows": rows})
for r in rows: print(r)
