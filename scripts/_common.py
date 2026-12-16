import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
FIG = ROOT / "reports" / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def save(name, obj):
    (RES / name).write_text(json.dumps(obj, indent=1, default=float))


def load(name):
    return json.loads((RES / name).read_text())
