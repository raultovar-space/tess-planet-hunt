"""A survivor that repeats a rejected signal's period is a leftover, not a new candidate."""
import json
import os
import tempfile

from dedupe import duplicates

with tempfile.TemporaryDirectory() as d:
    def rep(key, tic, period, snr, kill=None):
        json.dump({"key": key, "tic": tic, "period": period, "snr_box": snr, "passed_all": kill is None, "kill_step": kill},
                  open(os.path.join(d, key + ".json"), "w"))
    rep("A_1_0", 1, 1.43650, 38, "4_density")
    rep("A_1_1", 1, 1.43673, 37)
    rep("A_2_0", 2, 10.0, 6, "1b_snr")   # only too weak: says nothing against the survivor
    rep("A_2_1", 2, 10.001, 12)
    rep("A_3_0", 3, 20.0, 15)
    rep("A_3_1", 3, 10.0, 9)             # alias of a stronger survivor
    rep("A_4_0", 4, 20.0, 15, "4_density")
    rep("A_4_1", 4, 33.0, 9)             # different period: kept
    assert duplicates(d) == {"A_1_1": "A_1_0", "A_3_1": "A_3_0"}
print("ok")
