"""
Self-Supervised Learning for Brain MRI Tumor Classification Under Limited Annotation
Umutoni Justine - 92200133048

Runs all steps in order. If it stops, run it again: finished parts are skipped.
"""
import finetune
import linear_eval
import make_report
import pretrain
from config import CFG
from data_loader import load_data
from utils import get_args, start_run

if __name__ == "__main__":
    args = get_args("Run the complete project")
    start_run(args, "full run")
    data = load_data(args.data, CFG)
    pretrain.run(args, data)        # step 1
    finetune.run(args, data)        # step 2
    linear_eval.run(args, data)     # step 3
    make_report.run(args, data)     # step 4
