import json
from pathlib import Path

root = Path("docs")
js = (root / "results.js").read_text(encoding="utf8")
data = json.loads(js.removeprefix("const results = ").removesuffix(";"))
m, rows = data["metrics"], data["options"]
assert len(rows) == 60
assert all(len(row) == 3 and all(row) for row in rows)
assert m["Model MAE"] < m["Persistence MAE"]
assert "results.js" in (root / "index.html").read_text(encoding="utf8")
print("Verified grid-forecast")
