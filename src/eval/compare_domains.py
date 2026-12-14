"""
Compare many DST prediction JSONs (one model/run per file) against one reference JSON.

Usage:
    python compare_domains.py --hyp_dir path/to/jsons --refs ref.json --output_dir out/

Every *.json in --hyp_dir is one "model" (its name = file name without .json).
Expected format of each file (same as before):
    {conv_id: [turn_state, ...]}  where turn_state is {domain: {slot: value}}
    or {'state': {domain: {slot: value}}}.

Outputs (in --output_dir):
    compare_by_domain.png      domain recall + slot-value accuracy, per domain
    compare_by_slot_type.png   slot-value accuracy per slot type (big/small values, numerical, times, categorical)
    compare_by_slot_type_key.png  slot key recall per slot type (same models/order)
    compare_by_slot.png        slot-value accuracy + key recall per slot (all domains pooled)
    compare_domains_results.txt  the same numbers as tables

A slot value counts as correct only if domain, slot key and exact (string) value are right.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- slot types
# A slot may belong to several types (groups overlap on purpose). Edit freely.
SLOT_TYPES = {
    'big_values':   ['arriveby', 'leaveat', 'time', 'name', 'departure', 'destination', 'food', 'type'],
    'small_values': ['pricerange', 'day', 'area', 'people', 'stars'],
    'numerical':    ['phonenumber', 'postcode', 'idnumber', 'platenumber', 'email',   # spokenwoz
                     'people', 'stars', 'stay'],
    'times':        ['arriveby', 'leaveat', 'time'],
    'categorical':  ['pricerange', 'day', 'area', 'food', 'department', 'internet', 'parking'],
}
PREFERRED_DOMAIN_ORDER = ['taxi', 'hotel', 'restaurant', 'attraction', 'train', 'profile']


def slot_types(slot):
    return [t for t, slots in SLOT_TYPES.items() if slot in slots] or ['other']


# ---------------------------------------------------------------- helpers
def get_state(hyp, conv, idx):
    """Return the hyp state dict for a turn, or None if the turn is missing."""
    try:
        entry = hyp[conv][idx]
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(entry, dict) and 'state' in entry:
        entry = entry['state']
    return entry if isinstance(entry, dict) else {}


def new_counter():
    return defaultdict(lambda: [0, 0])  # [correct, total]


def acc(c):
    return c[0] / c[1] if c[1] else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refs', type=str,
                        default='/mnt/matylda6/ivendrame/wavlm_connector_lm/notebooks/json_compare/ref.json')
    parser.add_argument('--hyp_dir', type=str, required=True, help='folder with one hypothesis JSON per model')
    parser.add_argument('--pattern', type=str, default='*.json', help='glob pattern inside hyp_dir')
    parser.add_argument('--output_dir', type=str, default='.')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    report_file = open(os.path.join(args.output_dir, 'compare_domains_results.txt'), 'w')

    def report(*values):
        print(*values)
        print(*values, file=report_file)
        report_file.flush()

    refs = json.load(open(args.refs))
    ref_abs = os.path.abspath(args.refs)

    # ---- load all hypothesis files
    hyps = {}
    for path in sorted(glob.glob(os.path.join(args.hyp_dir, args.pattern))):
        if os.path.abspath(path) == ref_abs:
            continue
        try:
            data = json.load(open(path))
        except Exception as e:
            report(f'skipping {path}: cannot read ({e})')
            continue
        if not isinstance(data, dict):
            report(f'skipping {path}: top level is not a dict')
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        hyps[name] = data
    if not hyps:
        raise SystemExit(f'no usable JSON files in {args.hyp_dir}')
    models = list(hyps)
    report(f'{len(models)} models: {models}')

    # ---- count
    stats = {}
    false_domains = {}
    missing_turns = {}
    unknown_slots = set()
    for model, hyp in hyps.items():
        domain_recall, domain_acc, type_acc = new_counter(), new_counter(), new_counter()
        slot_acc, slot_key, type_key = new_counter(), new_counter(), new_counter()
        fd = defaultdict(int)
        n_missing = 0
        for conv, turns in refs.items():
            for idx, turn in enumerate(turns):
                hyp_state = get_state(hyp, conv, idx)
                if hyp_state is None:
                    n_missing += 1
                    hyp_state = {}
                for domain in hyp_state:
                    if domain not in turn:
                        fd[domain] += 1
                for domain, slots in turn.items():
                    domain_recall[domain][1] += 1
                    domain_recall['ALL'][1] += 1
                    if domain in hyp_state:
                        domain_recall[domain][0] += 1
                        domain_recall['ALL'][0] += 1
                    hyp_dom = hyp_state.get(domain, {})
                    if not isinstance(hyp_dom, dict):
                        hyp_dom = {}
                    for slot, ref_value in slots.items():
                        types = slot_types(slot)
                        if types == ['other']:
                            unknown_slots.add(slot)
                        key_ok = slot in hyp_dom
                        correct = key_ok and str(hyp_dom[slot]) == str(ref_value)
                        for counter, k in [(domain_acc, domain), (slot_acc, slot), (type_acc, 'ALL')] + \
                                          [(type_acc, t) for t in types]:
                            counter[k][1] += 1
                            counter[k][0] += int(correct)
                        for t in types + ['ALL']:
                            type_key[t][1] += 1
                            type_key[t][0] += int(key_ok)
                        slot_key[slot][1] += 1
                        slot_key[slot][0] += int(key_ok)
                        domain_acc['ALL'][1] += 1
                        domain_acc['ALL'][0] += int(correct)
        stats[model] = dict(domain_recall=domain_recall, domain_acc=domain_acc, type_acc=type_acc,
                            slot_acc=slot_acc, slot_key=slot_key, type_key=type_key)
        false_domains[model] = dict(fd)
        missing_turns[model] = n_missing

    if unknown_slots:
        report('slots not in any slot type (put them in SLOT_TYPES):', sorted(unknown_slots))
    for m in models:
        if missing_turns[m]:
            report(f'WARNING {m}: {missing_turns[m]} reference turns missing in hypothesis (counted as empty state)')

    # ---- order models from worst to best overall slot value accuracy (used in every table and plot)
    models = sorted(models, key=lambda m: acc(stats[m]['type_acc']['ALL']))
    report('models sorted worst -> best (overall slot value accuracy): ' +
           ', '.join(f"{m} ({acc(stats[m]['type_acc']['ALL']):.3f})" for m in models))

    # ---- label sets (same refs for every model, so take totals from the first)
    ref_stats = stats[models[0]]
    all_domains = [d for d in ref_stats['domain_acc'] if d != 'ALL']
    domains = [d for d in PREFERRED_DOMAIN_ORDER if d in all_domains] + \
              sorted(d for d in all_domains if d not in PREFERRED_DOMAIN_ORDER)
    domains.append('ALL')
    type_order = list(SLOT_TYPES) + ['other']
    types = [t for t in type_order if ref_stats['type_acc'][t][1] > 0] + ['ALL']
    slots = sorted((s for s in ref_stats['slot_acc'] if ref_stats['slot_acc'][s][1] > 0),
                   key=lambda s: -ref_stats['slot_acc'][s][1])

    # ---- text tables
    def table(title, key, labels):
        report(f'\n== {title} ==')
        report(f"{'':14}{'n':>8}  " + '  '.join(f'{m[:22]:>22}' for m in models))
        for lab in labels:
            n = stats[models[0]][key][lab][1]
            report(f'{lab:14}{n:>8}  ' + '  '.join(f'{acc(stats[m][key][lab]):>22.3f}' for m in models))

    table('domain recall (domain present in hyp)', 'domain_recall', domains)
    table('slot value accuracy by domain', 'domain_acc', domains)
    table('slot value accuracy by slot type', 'type_acc', types)
    table('slot key recall by slot type', 'type_key', types)
    table('slot value accuracy by slot (all domains pooled)', 'slot_acc', slots)
    table('slot key recall by slot (all domains pooled)', 'slot_key', slots)
    report('\ndomains predicted but not in reference:')
    for m in models:
        report(f'  {m}: {false_domains[m]}')

    # ---- plotting
    cmap = plt.get_cmap('tab10' if len(models) <= 10 else 'tab20')
    colors = [cmap(i % cmap.N) for i in range(len(models))]

    def bars(ax, key, labels, title):
        n_models = len(models)
        width = 0.8 / n_models
        xs = range(len(labels))
        for i, m in enumerate(models):
            vals = [acc(stats[m][key][lab]) for lab in labels]
            pos = [x - 0.4 + width * (i + 0.5) for x in xs]
            cont = ax.bar(pos, vals, width=width, label=m, color=colors[i])
            if n_models <= 4:
                ax.bar_label(cont, fmt='%.2f', fontsize=6, padding=1)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f'{lab}\n(n={stats[models[0]][key][lab][1]})' for lab in labels],
                           rotation=45 if len(labels) > 8 else 0, ha='right' if len(labels) > 8 else 'center')
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)

    def fig_width(n_labels):
        return min(40, max(8, n_labels * (0.35 * len(models) + 0.5)))

    def finish(fig, name):
        handles, labels_ = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels_, loc='lower center', ncol=min(len(models), 4), fontsize=8)
        fig.tight_layout(rect=(0, 0.04 + 0.03 * ((len(models) - 1) // 4), 1, 1))
        fig.savefig(os.path.join(args.output_dir, name), dpi=150)
        plt.close(fig)

    # by domain: recall + value accuracy
    fig, axes = plt.subplots(2, 1, figsize=(fig_width(len(domains)), 8))
    bars(axes[0], 'domain_recall', domains, 'domain recall')
    bars(axes[1], 'domain_acc', domains, 'slot value accuracy')
    finish(fig, 'compare_by_domain.png')

    # by slot type
    fig, ax = plt.subplots(1, 1, figsize=(fig_width(len(types)), 4.5))
    bars(ax, 'type_acc', types, 'slot value accuracy by slot type')
    finish(fig, 'compare_by_slot_type.png')

    # by slot type, key recall only
    fig, ax = plt.subplots(1, 1, figsize=(fig_width(len(types)), 4.5))
    bars(ax, 'type_key', types, 'slot key recall by slot type')
    finish(fig, 'compare_by_slot_type_key.png')

    # by slot (pooled over domains)
    fig, axes = plt.subplots(2, 1, figsize=(fig_width(len(slots)), 8))
    bars(axes[0], 'slot_acc', slots, 'slot value accuracy by slot (all domains pooled)')
    bars(axes[1], 'slot_key', slots, 'slot key recall by slot (all domains pooled)')
    finish(fig, 'compare_by_slot.png')

    report_file.close()


if __name__ == '__main__':
    main()
