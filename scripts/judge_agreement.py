"""Compare debrief scores from the judge and the keyword heuristic with human labels.

    python scripts/judge_agreement.py labels.json [results/debriefs/debriefs_v1.json]

labels.json is what the labelling page's Copy button produces: a list of
{"id", "acknowledges", "explains", "corrects", "deflects", "score"}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.judge import agreement  # noqa: E402


def main() -> None:
    labels = {x["id"]: x for x in json.load(open(sys.argv[1]))}
    items = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "results/debriefs/debriefs_v1.json"))
    rows = [it for it in items if it["id"] in labels and labels[it["id"]].get("score") is not None]
    human = [labels[it["id"]]["score"] for it in rows]
    judge = [it["judge"]["score"] for it in rows]
    heur = [it["keyword_heuristic"] for it in rows]
    print("judge vs human:    ", agreement(judge, human))
    print("heuristic vs human:", agreement(heur, human))
    for k in ("acknowledges", "explains", "corrects", "deflects"):
        same = sum(int(labels[it["id"]][k]) == int(it["judge"][k]) for it in rows)
        print(f"  {k:13s} judge matches human on {same}/{len(rows)}")


if __name__ == "__main__":
    main()
