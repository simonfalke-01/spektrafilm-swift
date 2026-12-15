"""Merge a verified SPEKTRA_CALIBRATE output while retaining source order and Negs overrides."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
filters = root / "Sources/SpektraEngine/Resources/neutral_print_filters.json"
negs = root / "tools/negs_stocks.json"
candidate = json.loads(Path(sys.argv[1]).read_text())
for path, indent in [(filters, 4), (negs, 1)]:
    original = path.read_text()
    data = json.loads(original)
    mapping = data if path == filters else data["solvedNeutralPrintFilters"]
    count = 0
    for paper, lamps in mapping.items():
        for lamp, films in lamps.items():
            for stock, previous in films.items():
                solved = candidate[paper][lamp][stock]
                if previous != solved:
                    films[stock] = solved
                    count += 1
    print(path.name, count)
    path.write_text(json.dumps(data, indent=indent, ensure_ascii=False, allow_nan=False) +
                    ("\n" if original.endswith("\n") else ""))
