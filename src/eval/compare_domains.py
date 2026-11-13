import json
import os
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--refs', type=str, default='/mnt/matylda6/ivendrame/wavlm_connector_lm/notebooks/json_compare/ref.json')
parser.add_argument('--hyp_text', type=str, default='/mnt/matylda6/ivendrame/wavlm_connector_lm/notebooks/json_compare/hyp_text.json')
parser.add_argument('--hyp_notext', type=str, default='/mnt/matylda6/ivendrame/wavlm_connector_lm/notebooks/json_compare/hyp_noText.json')

parser.add_argument('--output_dir', type=str, default='.')
args = parser.parse_args()

refs = json.load(open(args.refs))
hyps = {'text': json.load(open(args.hyp_text)), 'no_text': json.load(open(args.hyp_notext))}

domains = ['taxi', 'hotel', 'restaurant', 'attraction', 'train']
name_slots = ['name', 'departure', 'destination']  # slots with proper names (places, hotels, restaurants...)
number_slots = ['phonenumber', 'postcode', 'idnumber', 'platenumber'] #only spokenwoz!
time_slots = ['arriveby', 'leaveat', 'time']  # 
yesno_slots = ['internet', 'parking']  # slots with yes/no values
small_numbers = ['people', 'stars', 'stay']  # slots with small numbers (1-5)
closed_sets = ['pricerange', 'day', 'type', 'area', 'food']  # slots with closed sets of values (cheap, moderate, expensive, monday, tuesday, ...)
skip_big_values =  ["platenumber", "email", "phonenumber", "idnumber"]
what_to_check = ['domain','names', 'spokenwoz_numerical', 'times','yesno', 'small_numbers','closed_sets','skipped_big_values','other']  # what to check for each domain

# counts[model][domain][what] = [correct, total]
counts = {m: {d: {w: [0, 0] for w in what_to_check} for d in domains} for m in hyps}
# domains that the model predicted but are not in the reference (e.g. hospital)
false_domains = {m: {} for m in hyps}

for model, hyp in hyps.items():
    for conv, turns in refs.items():
        for idx, turn in enumerate(turns):
            if 'state' in (hyp[conv][idx]):
                hyp_state = hyp[conv][idx]['state']
            else:
                hyp_state = hyp[conv][idx]
            for domain in hyp_state:
                if domain not in turn:
                    false_domains[model][domain] = false_domains[model].get(domain, 0) + 1

            for domain, slots in turn.items():
                if domain not in domains:
                    continue
                counts[model][domain]['domain'][1] += 1
                if domain in hyp_state:
                    counts[model][domain]['domain'][0] += 1

                for slot, ref_value in slots.items():
                    ref_value = str(ref_value)
                    if slot in name_slots:
                        group = 'names'
                    # elif any(c.isdigit() for c in ref_value):
                    elif slot in time_slots:
                        group = 'times'
                    elif slot in number_slots:
                        group = 'numerical_values'
                    elif slot in yesno_slots:
                        group = 'yesno'
                    elif slot in small_numbers:
                        group = 'small_numbers'
                    elif slot in closed_sets:
                        group = 'closed_sets'
                    
                    else:
                        print(f"Warning: slot {slot} not in any group, domain {domain}, conv {conv}, turn {idx}")
                        group='other' 
                    if slot in skip_big_values:
                        group = 'skipped_big_values'
                    counts[model][domain][group][1] += 1
                    # correct only if the domain, the slot key and the exact value are all right
                    if isinstance(hyp_state, dict):
                        if isinstance(hyp_state.get(domain, {}), dict):
                            if str(hyp_state.get(domain, {}).get(slot,{})) == ref_value:
                                counts[model][domain][group][0] += 1
                

overall = {}
for what in what_to_check:
    print(what)
    overall[what] = {"text":[0,0], "no_text":[0,0]}
    for d in domains:
        t = counts['text'][d][what]
        n = counts['no_text'][d][what]
        acc_t = t[0] / max(t[1], 1)
        acc_n = n[0] / max(n[1], 1)
        print(f"  {d:11} text {acc_t:.3f}  no text {acc_n:.3f}  diff {acc_t - acc_n:+.3f}  (n={t[1]})")
        overall[what]["text"] = [overall[what]["text"][0] + t[0], overall[what]["text"][1] + t[1]]
        overall[what]["no_text"] = [overall[what]["no_text"][0] + n[0], overall[what]["no_text"][1] + n[1]]
        
    print(f"overall text {overall[what]['text'][0] / max(overall[what]['text'][1], 1):.3f}  no text {overall[what]['no_text'][0] / max(overall[what]['no_text'][1], 1):.3f}  diff {(overall[what]['text'][0] / max(overall[what]['text'][1], 1)) - (overall[what]['no_text'][0] / max(overall[what]['no_text'][1], 1)):+.3f}  (n={overall[what]['text'][1]})")
print('domains predicted but not in reference:', false_domains)

# titles = {'domain': 'domain recall', 'names': 'proper names accuracy', 'numbers': 'numerical values accuracy'}
to_plot = [what for what in what_to_check if overall[what]["text"][0] > 0]
print(to_plot)
fig, axes = plt.subplots(1, len(to_plot), figsize=(25, 4))
x = range(len(domains))
for ax, what in zip(axes, to_plot):
    for i, model in enumerate(hyps):
        acc = [counts[model][d][what][0] / max(counts[model][d][what][1], 1) for d in domains]
        ax.bar([j + 0.4 * i for j in x], acc, width=0.4, label=model)
        ax.set_xticks([j + 0.2 for j in x])
        ax.set_xticklabels(domains)
        ax.set_title(what)
        ax.set_ylim(0, 1)
        ax.legend()
plt.tight_layout()
os.makedirs(args.output_dir, exist_ok=True)
plt.savefig(os.path.join(args.output_dir, 'compare_domains.png'), dpi=150)

dict_acc = {'text' : [], 'no_text': []}
for what in to_plot:
    # acc = [overall[what][model][0] / max(overall[what][model][1], 1) for model in hyps]
    dict_acc['text'].append(overall[what]['text'][0] / max(overall[what]['text'][1], 1))
    dict_acc['no_text'].append(overall[what]['no_text'][0] / max(overall[what]['no_text'][1], 1))

fig, ax = plt.subplots(1, 1, figsize=(10, 4))
res = ax.grouped_bar(dict_acc, tick_labels=to_plot, group_spacing=1)
for container in res.bar_containers:
    
    ax.bar_label(container, padding=3,fmt='%.2f', fontsize=8)

ax.set_title("overall by slots group")
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(args.output_dir, 'compare_domains_overall_by_model.png'), dpi=150)


name_slots = ['name', 'departure', 'destination']  # slots with proper names (places, hotels, restaurants...)
number_slots = ['phonenumber', 'postcode', 'idnumber', 'platenumber'] #only spokenwoz!
time_slots = ['arriveby', 'leaveat', 'time']  # 
yesno_slots = ['internet', 'parking']  # slots with yes/no values
small_numbers = ['people', 'stars', 'stay']  # slots with small numbers (1-5)
closed_sets = ['pricerange', 'day', 'type', 'area', 'food']  # slots with closed sets of values (cheap, moderate, expensive, monday, tuesday, ...)
skip_big_values =  ["platenumber", "email", "phonenumber", "idnumber"]  # slots with big values
what_to_check = ['key', 'names', 'times', 'numerical_values', 'yesno', 'small_numbers', 'closed_sets', 'skipped_big_values']

all_slots = name_slots + number_slots + time_slots + yesno_slots + small_numbers + closed_sets + skip_big_values
# counts[model][slot][what] = [correct, total]
counts = {m: {s: {w: [0, 0] for w in what_to_check} for s in all_slots} for m in hyps}
# domains that the model predicted but are not in the reference (e.g. hospital)
false_domains = {m: {} for m in hyps}
unknown_slots = set()

for model, hyp in hyps.items():
    for conv, turns in refs.items():
        for idx, turn in enumerate(turns):
            
            if 'state' in (hyp[conv][idx]):
                hyp_state = hyp[conv][idx]['state']
            else:
                hyp_state = hyp[conv][idx]
            # hyp_state = hyp[conv][idx]['state']

            for domain in hyp_state:
                if domain not in turn:
                    false_domains[model][domain] = false_domains[model].get(domain, 0) + 1

            for domain, slots in turn.items():
                for slot, ref_value in slots.items():
                    ref_value = str(ref_value)
                    if slot in name_slots:
                        group = 'names'
                    elif slot in time_slots:
                        group = 'times'
                    elif slot in number_slots:
                        group = 'numerical_values'
                    elif slot in yesno_slots:
                        group = 'yesno'
                    elif slot in small_numbers:
                        group = 'small_numbers'
                    elif slot in closed_sets:
                        group = 'closed_sets'
                    else:
                        unknown_slots.add(slot)
                        continue
                    if slot in skip_big_values:
                        group = 'skipped_big_values'
                    
                    
                    # key recall: is the slot key present in the hyp
                    counts[model][slot]['key'][1] += 1
                    if slot in hyp_state.get(domain, {}):
                        counts[model][slot]['key'][0] += 1

                    # value accuracy: domain, key and exact value must be right
                    counts[model][slot][group][1] += 1
                    if str(hyp_state.get(domain, {}).get(slot)) == ref_value:
                        counts[model][slot][group][0] += 1

print('slots not in any group:', unknown_slots)

to_plot = [w for w in what_to_check if sum(counts['text'][s][w][1] for s in all_slots) > 0]
print(to_plot)
fig, axes = plt.subplots(1, len(to_plot), figsize=(5 * len(to_plot), 4), squeeze=False)
for ax, what in zip(axes[0], to_plot):
    slots_here = [s for s in all_slots if counts['text'][s][what][1] > 0]
    x = range(len(slots_here))
    for i, model in enumerate(hyps):
        acc = [counts[model][s][what][0] / max(counts[model][s][what][1], 1) for s in slots_here]
        ax.bar([j + 0.4 * i for j in x], acc, width=0.4, label=model)
    ax.set_xticks([j + 0.2 for j in x])
    ax.set_xticklabels(slots_here, rotation=45)
    ax.set_title(what)
    ax.set_ylim(0, 1)
    ax.legend()
plt.tight_layout()
os.makedirs(args.output_dir, exist_ok=True)
plt.savefig(os.path.join(args.output_dir, 'compare_slots.png'), dpi=150)