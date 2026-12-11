"""Measure a serial round and a four-worker round on the same fresh checks."""
import copy
import json
from pathlib import Path
from time import perf_counter

from voting_nli.cases import read_booklet
from voting_nli.dialogue.workflow import _verify_round, write_json
from voting_nli.model import Model
from voting_nli.nli import Classifier

out = Path(__file__).resolve().parent
source = out / "worker-input.json"
log = json.loads(source.read_text())
booklet = read_booklet(Path(log["source"]["path"]))
passages = {p.id: p for p in booklet.passages}
template = copy.deepcopy(log["rounds"][-1])
model = Model()
summary = []
for workers in (1,4):
    state = {"vote": log["vote"], "verification_method": log["verification_method"],
             "rounds": [copy.deepcopy(template)]}
    start = perf_counter()
    _verify_round(state, out / f"round-{workers}.json", Classifier(model), passages, max_workers=workers)
    claims = state["rounds"][0]["claims"]
    summary.append({"workers": workers, "wall_seconds": perf_counter()-start,
                    "claims": [c["id"] for c in claims], "labels": [c["label"] for c in claims],
                    "metrics": {k: sum(c["metrics"][k] for c in claims) for k in claims[0]["metrics"]},
                    "source": str(source), "model": model.settings.model})
    write_json(out / "worker-results.json", summary)
