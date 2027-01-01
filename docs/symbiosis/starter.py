"""Package only the checked-in synthetic A1 fixture and exported C1 preset."""
from pathlib import Path
import json

here = Path(__file__).resolve().parent
project = json.loads((here / "A1.symbiosis").read_text())
device = json.loads((here / "C1.symbiosis-preset").read_text())["device"]
device.update(id=5, track=1)
project["modules"].insert(2, device)
project["cables"][1:2] = [[2, 0, 5, 0], [5, 0, 3, 0]]
# Match the circuit settings everywhere except Character. Leave OPEN free on Plain.
for setting in device["settings"]:
    if setting["name"] == "CHARACTER":
        setting["value"] = 0
track = project["tracks"][0]
track["clips"].append(dict(track["clips"][0], name="C1 fitted", scene=3, knobs=[
    dict(module=5, setting="CHARACTER", corners=[[0, 8192]])
]))
for item in project["export"]:
    if item["name"] == "to":
        item["value"] = 4
print(json.dumps(project, indent=2))
