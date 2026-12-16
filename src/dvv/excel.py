"""Excel workbook with live formulas (IRS par rate, Black-Scholes, Garman-Kohlhagen, Bachelier) and a recalculation check."""
from __future__ import annotations
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from . import instruments as I, models, validation as V
from .curves import add_months, year_frac_365


def build(mk, path):
    cx = V.Ctx(mk)
    v, d, p = cx.v, cx.d, cx.p
    wb = Workbook()
    ws = wb.active; ws.title = "Inputs"
    bold = Font(bold=True); inp = PatternFill("solid", fgColor="FFF2CC")
    mat, T = cx.T_of(12)
    r_usd = float(mk.usd.zero(T)); r_eur = float(d.zero(T))
    F = I.fx_forward(mk.eurusd, mk.usd, d, T)
    S_sw = I.swaption_price(v, 1, 5, 0.0, d, p, mk.norm_vol, True, 1.0)[1]
    _, S_fwd, A_sw = I.swaption_price(v, 1, 5, S_sw, d, p, mk.norm_vol, True, 1.0)
    Te = year_frac_365(v, add_months(v, 12))
    rows = [
        ("Equity option (Black-Scholes), 1y ATM", None),
        ("Spot S&P 500", mk.spx), ("Strike", mk.spx), ("Risk-free rate r (cc, USD zero 1y)", r_usd),
        ("Dividend yield q (assumed)", mk.div_yield), ("Volatility (VIX/100)", mk.vix / 100), ("Maturity T (years)", T),
        ("", None),
        ("FX option (Garman-Kohlhagen), 1y ATM-forward", None),
        ("Spot EURUSD", mk.eurusd), ("Strike (ATM forward)", F), ("Domestic rate USD (cc)", r_usd),
        ("Foreign rate EUR (cc)", r_eur), ("Volatility (1y realised)", mk.fx_vol), ("Maturity T (years)", T),
        ("", None),
        ("Swaption 1y5y payer (Bachelier), ATM", None),
        ("Forward swap rate F", S_fwd), ("Strike K", S_fwd), ("Normal vol (assumed)", mk.norm_vol), ("Expiry T (years)", Te),
        ("Annuity (OIS-discounted, from Python curves)", A_sw), ("Notional", 10_000_000.0),
    ]
    ws["A1"] = "Inputs (yellow). Curve-derived values come from the Python curves; everything on the other sheets is a formula."
    ws["A1"].font = bold
    for i, (lab, val) in enumerate(rows, start=2):
        ws.cell(i, 1, lab)
        if val is None:
            ws.cell(i, 1).font = bold
        else:
            c = ws.cell(i, 2, val); c.fill = inp
    ws.column_dimensions["A"].width = 52; ws.column_dimensions["B"].width = 16
    # rows: equity B3..B8, FX B11..B16, swaption B19..B24 (A1 title, rows start at 2)
    pr = wb.create_sheet("Pricing")
    f = [
        ("Black-Scholes call/put (equity)", None, None),
        ("d1", "=(LN(Inputs!B3/Inputs!B4)+(Inputs!B5-Inputs!B6+Inputs!B7^2/2)*Inputs!B8)/(Inputs!B7*SQRT(Inputs!B8))", None),
        ("d2", "=B2-Inputs!B7*SQRT(Inputs!B8)", None),
        ("Call", "=Inputs!B3*EXP(-Inputs!B6*Inputs!B8)*NORMSDIST(B2)-Inputs!B4*EXP(-Inputs!B5*Inputs!B8)*NORMSDIST(B3)", "equity_call"),
        ("Put", "=Inputs!B4*EXP(-Inputs!B5*Inputs!B8)*NORMSDIST(-B3)-Inputs!B3*EXP(-Inputs!B6*Inputs!B8)*NORMSDIST(-B2)", "equity_put"),
        ("Call delta", "=EXP(-Inputs!B6*Inputs!B8)*NORMSDIST(B2)", None),
        ("", None, None),
        ("Garman-Kohlhagen call/put (USD per EUR)", None, None),
        ("d1", "=(LN(Inputs!B11/Inputs!B12)+(Inputs!B13-Inputs!B14+Inputs!B15^2/2)*Inputs!B16)/(Inputs!B15*SQRT(Inputs!B16))", None),
        ("d2", "=B9-Inputs!B15*SQRT(Inputs!B16)", None),
        ("Call", "=Inputs!B11*EXP(-Inputs!B14*Inputs!B16)*NORMSDIST(B9)-Inputs!B12*EXP(-Inputs!B13*Inputs!B16)*NORMSDIST(B10)", "fx_call"),
        ("Put", "=Inputs!B12*EXP(-Inputs!B13*Inputs!B16)*NORMSDIST(-B10)-Inputs!B11*EXP(-Inputs!B14*Inputs!B16)*NORMSDIST(-B9)", "fx_put"),
        ("", None, None),
        ("Bachelier payer swaption (EUR)", None, None),
        ("d", "=(Inputs!B19-Inputs!B20)/(Inputs!B21*SQRT(Inputs!B22))", None),
        ("Payer price", "=Inputs!B23*Inputs!B24*((Inputs!B19-Inputs!B20)*NORMSDIST(B15)+Inputs!B21*SQRT(Inputs!B22)*EXP(-B15^2/2)/SQRT(2*PI()))", "swaption_payer"),
        ("Receiver price", "=Inputs!B23*Inputs!B24*((Inputs!B20-Inputs!B19)*NORMSDIST(-B15)+Inputs!B21*SQRT(Inputs!B22)*EXP(-B15^2/2)/SQRT(2*PI()))", "swaption_receiver"),
    ]
    pr.column_dimensions["A"].width = 40; pr.column_dimensions["B"].width = 18
    keys = {}
    for i, (lab, form, key) in enumerate(f, start=1):
        pr.cell(i, 1, lab)
        if form is None and lab:
            pr.cell(i, 1).font = bold
        elif form:
            pr.cell(i, 2, form)
        if key:
            keys[key] = f"Pricing!B{i}"
    # IRS sheet: 5y
    ir = wb.create_sheet("IRS")
    ir["A1"] = "5y EUR IRS par rate (fixed annual 30/360, float semi-annual ACT/360). Discount factors from the Python curves."
    ir["A1"].font = bold
    heads = ["Float period", "tau ACT/360", "Proj DF start", "Proj DF end", "Forward rate", "Disc DF end", "PV float per unit"]
    for j, h in enumerate(heads, 1):
        ir.cell(3, j, h).font = bold
    fl = I.schedule(v, 5, 6)
    for i, (a_, b_) in enumerate(zip(fl[:-1], fl[1:])):
        r = 4 + i
        ir.cell(r, 1, i + 1)
        ir.cell(r, 2, I.yf_act360(a_, b_)).fill = inp
        ir.cell(r, 3, p.df_date(a_)).fill = inp
        ir.cell(r, 4, p.df_date(b_)).fill = inp
        ir.cell(r, 5, f"=(C{r}/D{r}-1)/B{r}")
        ir.cell(r, 6, d.df_date(b_)).fill = inp
        ir.cell(r, 7, f"=B{r}*E{r}*F{r}")
    last_fl = 4 + len(fl) - 2
    ir.cell(16, 1, "Fixed period").font = bold; ir.cell(16, 2, "tau 30/360").font = bold; ir.cell(16, 3, "Disc DF end").font = bold
    fx_ = I.schedule(v, 5, 12)
    for i, (a_, b_) in enumerate(zip(fx_[:-1], fx_[1:])):
        r = 17 + i
        ir.cell(r, 1, i + 1); ir.cell(r, 2, I.yf_30360(a_, b_)).fill = inp; ir.cell(r, 3, d.df_date(b_)).fill = inp
    last_fx = 17 + len(fx_) - 2
    ir.cell(24, 1, "PV float leg (per unit)"); ir.cell(24, 2, f"=SUM(G4:G{last_fl})")
    ir.cell(25, 1, "Annuity"); ir.cell(25, 2, f"=SUMPRODUCT(B17:B{last_fx},C17:C{last_fx})")
    ir.cell(26, 1, "Par rate"); ir.cell(26, 2, "=B24/B25"); ir.cell(26, 2).number_format = "0.000000%"
    keys["irs5_par"] = "IRS!B26"
    ir.column_dimensions["A"].width = 26
    for c in "BCDEFG":
        ir.column_dimensions[c].width = 16
    wb.save(path)
    expected = {
        "equity_call": models.black_scholes(mk.spx, mk.spx, r_usd, mk.div_yield, mk.vix / 100, T, True),
        "equity_put": models.black_scholes(mk.spx, mk.spx, r_usd, mk.div_yield, mk.vix / 100, T, False),
        "fx_call": models.garman_kohlhagen(mk.eurusd, F, r_usd, r_eur, mk.fx_vol, T, True),
        "fx_put": models.garman_kohlhagen(mk.eurusd, F, r_usd, r_eur, mk.fx_vol, T, False),
        "swaption_payer": I.swaption_price(v, 1, 5, S_fwd, d, p, mk.norm_vol, True, 10_000_000.0)[0],
        "swaption_receiver": I.swaption_price(v, 1, 5, S_fwd, d, p, mk.norm_vol, False, 10_000_000.0)[0],
        "irs5_par": I.IRS(v, 5, 0.0, 1.0).par_rate(d, p),
    }
    return keys, expected


def recalc(path, keys):
    """Recalculate the workbook with the `formulas` library (not Excel or LibreOffice) and return the values."""
    import formulas
    xl = formulas.ExcelModel().loads(str(path)).finish()
    sol = xl.calculate()
    out = {}
    fname = str(path.name).upper() if hasattr(path, "name") else str(path).upper()
    for k, ref in keys.items():
        sheet, cell = ref.split("!")
        for key, val in sol.items():
            if key.upper().endswith(f"]{sheet.upper()}'!{cell}") or key.upper().endswith(f"{sheet.upper()}!{cell}") or key.upper().endswith(f"]{sheet.upper()}'!{cell}".replace("'", "")):
                out[k] = float(np.asarray(val.value).ravel()[0])
                break
    return out
