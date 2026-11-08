import json
import os
import argparse
from collections import defaultdict
import jiwer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import compute_metrics

COUNT_KEYS = ["domain_tp", "domain_fp", "domain_fn",
              "slot_k_tp", "slot_k_fp", "slot_k_fn",
              "slot_v_tp", "slot_v_fp", "slot_v_fn",
              "num_erroneous_turns", "num_turns"]


def load_turns(path):
    # ASSUMED format of predictions_{ds_name}_all.json:
    #   {dialog_id: [{"ref": "<ref dst string>", "hyp": "<hyp dst string>"}, ...]}  (list index = turn index)
    # if your jga_dict looks different, change only this function, it must return [(turn_idx, ref, hyp), ...]
    preds = json.load(open(path))
    turns = []
    for dialog_id, dialog in preds.items():
        for t, turn in enumerate(dialog):
            turns.append((t, turn["ref"], turn["hyp"]))
    return turns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=str, required=True, help='predictions_{ds_name}_all.json from inference_generate.py')
    parser.add_argument('--output_dir', type=str, required=True, help='where to save turnwise json and png')
    parser.add_argument('--domains_to_ignore', nargs='+', default=None)
    parser.add_argument('--slots_to_ignore', nargs='+', default=None)
    parser.add_argument('--min_samples', type=int, default=10, help='do not plot turn indices with fewer samples than this')
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    counts = defaultdict(lambda: {k: 0 for k in COUNT_KEYS})
    refs = defaultdict(list)
    hyps = defaultdict(list)
    for t, ref, hyp in load_turns(args.predictions):
        m = compute_metrics.compute_dst_training_metrics([ref], [hyp],
                                                         domains_to_ignore=args.domains_to_ignore,
                                                         slots_to_ignore=args.slots_to_ignore)
        refs[t] += m.pop("ref_labels")
        hyps[t] += m.pop("hyp_labels")
        for k in COUNT_KEYS:
            counts[t][k] += m[k]

    results = {}
    for t in sorted(counts):
        if counts[t]["num_turns"] < args.min_samples:
            continue
        res = compute_metrics.compute_dst_precision_recall_f1(counts[t])
        res["jga"] = (counts[t]["num_turns"] - counts[t]["num_erroneous_turns"]) / counts[t]["num_turns"]
        pairs = [(r, h) for r, h in zip(refs[t], hyps[t]) if r.strip()]  # jiwer fails on empty refs
        if pairs:
            res["wer"] = jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs])
            res["cer"] = jiwer.cer([p[0] for p in pairs], [p[1] for p in pairs])
        res["num_turns"] = counts[t]["num_turns"]
        results[t] = res

    with open(os.path.join(args.output_dir, "turnwise_metrics.json"), "w") as f:
        json.dump(results, f, indent=4)

    names = list(next(iter(results.values())).keys())
    ncols = 3
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows), squeeze=False)
    turns = list(results.keys())
    for ax, name in zip(axes.flatten(), names):
        ax.plot(turns, [results[t].get(name) for t in turns], marker='o')
        ax.set_title(name)
        ax.set_xlabel('turn index')
        ax.grid(True)
    for ax in axes.flatten()[len(names):]:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "turnwise_metrics.png"), dpi=150)


if __name__ == '__main__':
    main()