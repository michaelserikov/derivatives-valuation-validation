import json, pathlib, re
import pytest
from openpyxl import load_workbook
from dvv import excel

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_workbook_has_live_formulas():
    wb = load_workbook(ROOT / "excel" / "pricing_check.xlsx")
    n = sum(1 for ws in wb for row in ws.iter_rows() for c in row if isinstance(c.value, str) and c.value.startswith("="))
    assert n >= 30


def test_workbook_recalculation_matches_python(mk, tmp_path):
    path = tmp_path / "pc.xlsx"
    keys, expected = excel.build(mk, path)
    calc = excel.recalc(path, keys)
    assert set(expected) <= set(calc)
    for k, v in expected.items():
        assert abs(calc[k] - v) / abs(v) < 1e-6, k


def _numbers(text):
    return set(re.findall(r"\d[\d,]*\.?\d*", text))


def test_readme_results_numbers_are_in_summary():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- RESULTS START -->")[1].split("<!-- RESULTS END -->")[0]
    summary = (ROOT / "results" / "summary.md").read_text(encoding="utf-8")
    assert block.strip()
    # the block is generated from the same result files; every number must occur in the summary or be derivable from it
    missing = [n for n in _numbers(block) if n.strip(",.") and n not in summary and n.rstrip("0").rstrip(".") not in summary]
    assert not missing, missing


def test_readme_states_required_caveats():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for phrase in ("research study on public data", "proxies", "assumed", "not a valuation"):
        assert phrase in readme
    assert "ifrs 9 compliant" not in readme.replace("never", "")


def test_no_forbidden_mentions_or_em_dashes():
    banned = ["co-authored", " ey ", "ernst"]
    skip = {".venv", ".git", "data", "__pycache__", ".pytest_cache"}
    for p in ROOT.rglob("*"):
        if p.is_dir() or any(s in p.parts for s in skip) or p.suffix not in {".py", ".md", ".txt", ".yml", ".json", ".csv"}:
            continue
        if p.name == "test_excel_docs.py":
            continue
        t = p.read_text(encoding="utf-8", errors="ignore").lower()
        for b in banned:
            assert b not in t, (p, b)
        assert "—" not in t, p
