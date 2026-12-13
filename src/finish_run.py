"""XAI/ADRS + shift decomposition for one task (run one process per task in parallel)."""
import sys
from prototype_run import log, run

task = sys.argv[1]
if len(sys.argv) > 2:                      # wait for another task to finish first (GPU is 4 GB)
    import time
    from prototype_run import LOG
    while f"finish {sys.argv[2]} finished" not in LOG.read_text(encoding="utf-8", errors="ignore"):
        time.sleep(60)
import os
if True:                                   # lighter demo setting (logged in DECISIONS.md)
    import prototype_run
    prototype_run.ENV.update(ANN_IG_STEPS="16", ANN_MC_PASSES="10")
log(f"finish {task} started")
run(["xai_reliability.py", "--model", "resnet3d", "--task", task, "--seed", "0", "--res", "2.0", "--external", "oasis3"])
run(["shift_decomposition.py", "--run", f"proto_ensemble_resnet3d_{task}", "--external", "oasis3", "--n_boot", "300"])
log(f"finish {task} finished")
