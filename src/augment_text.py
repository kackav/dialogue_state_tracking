import data
import random
import ast
import json
import re

SPECIAL_VALUES = {"", "dontcare", "none", "not mentioned", "not_mentioned"}
NUM_RANGES = {"people": (1, 8), "stay": (1, 7), "stars": (1, 5)}
_TIME_RE = re.compile(r"(\d{1,2})(?::(\d{2}))?(\s*)([AaPp][Mm])?")
_NUM_RE = re.compile(r"\d+")
TIME_SLOTS = {"time", "arriveby", "leaveat"}
_TIME_FULL = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(?:([ap])\.?\s?m\.?)?\s*$", re.IGNORECASE)

def _parse_time(v):
    """'7 pm' / '7:16 p.m.' / '19:00' -> (hour24, minute or None); None if it is not a time"""
    m = _TIME_FULL.match(v)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), m.group(2), m.group(3)
    if mi is None and ap is None:                       # a bare number is not a time
        return None
    if ap:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if ap.lower() == "p" else 0)
    elif h > 23:
        return None
    return h, (int(mi) if mi is not None else None)

def _time_variants(old, new):
    """{old_surface: new_surface} for every way a time is written in text; the new time is
    written in the SAME style as the old one that was found."""
    po, pn = _parse_time(old), _parse_time(new)
    if not po or not pn:
        return {}
    (ho, mo), (hn, mn) = po, pn
    h12o, apo = (ho % 12 or 12), ("a" if ho < 12 else "p")
    h12n, apn = (hn % 12 or 12), ("a" if hn < 12 else "p")
    out = {}
    for explicit_min in ([False, True] if mo in (None, 0) else [True]):      # "7 pm" and "7:00 pm"
        mo_s = f":{(mo or 0):02d}" if explicit_min else ""
        mn_s = f":{(mn or 0):02d}" if (explicit_min or mn not in (None, 0)) else ""
        for sp in ("", " "):
            for suf in ("m", ".m."):
                out[f"{h12o}{mo_s}{sp}{apo}{suf}"] = f"{h12n}{mn_s}{sp}{apn}{suf}"
    out.setdefault(f"{ho:02d}:{(mo or 0):02d}", f"{hn:02d}:{(mn or 0):02d}")   # 24h padded   "09:05"
    out.setdefault(f"{ho}:{(mo or 0):02d}", f"{hn}:{(mn or 0):02d}")           # 24h unpadded "9:05"
    out[old.strip().lower()] = new.strip()                                     # the slot's own form always wins
    return {k.lower(): v for k, v in out.items()}

def _split_keys(x):
    if x is None:
        return set()
    if isinstance(x, str):
        x = x.split()
    return {k.strip() for k in x if str(k).strip()}

def _replace_text(text, replacements):
    """single-pass, whole-word replace (no cascading, no partial-word hits)"""
    if not replacements or not text:
        return text
    olds = sorted(replacements, key=len, reverse=True)
    pattern = re.compile(r"(?<![\w:])(" + "|".join(re.escape(o) for o in olds) + r")(?![\w:]|\.\d)", re.IGNORECASE)
    return pattern.sub(lambda m: replacements[m.group(1).lower()], text)

class Augmentation:
    def __init__(self, augment_config, ontology=None, dataset=None):
        assert ontology is not None or dataset is not None, "need ontology or dataset"
        if ontology is None:
            "generating values ontology from dataset"
            self.val_ontology = data.build_ontology(dataset)['values_by_domain']
        else:
            self.val_ontology = ontology['values_by_domain'] if 'values_by_domain' in ontology else ontology
        self.augment_names = augment_config["names"]["do_augment"]
        self.augment_numbers = augment_config["numbers"]["do_augment"]
        self.augment_categorical = augment_config["categorical"]["do_augment"]
        
        self.any_numbers = augment_config["numbers"]["keys"] == "any"
        if self.any_numbers:
            augment_config["numbers"]["keys"] = ["leaveat", "time", "arriveby"]
        self.any_names = augment_config["names"]["keys"] == "any"
        self.any_categorical = augment_config["categorical"]["keys"] == "any"

        self.categorical_keys = _split_keys(augment_config["categorical"]["keys"].split())
        self.numbers_keys = _split_keys(augment_config["numbers"]["keys"])
        self.names_keys = _split_keys(augment_config["names"]["keys"])

        self.rng = random.Random(24) if augment_config['sampling'] == 'fixed' else random.Random()

    def replace_categorical(self, value, slot, domain, rng):
        
        pool = [str(v) for v in self.val_ontology[domain].get(slot, ()) if isinstance(v, str)]
        pool = sorted({
            v for v in pool
            if v != value and v.lower() not in SPECIAL_VALUES and "|" not in v and "<" not in v
        })
        return rng.choice(pool) if pool else value
    
    def sample_times(self, orig_value,rng):
        m = _TIME_RE.search(orig_value)
        if not m or (m.group(2) is None and m.group(4) is None):
            return orig_value                       # not a time ("5" alone is a number, not a time)
        h_s, min_s, space, suffix = m.groups()
        pad = len(h_s) == 2
        for _ in range(20):
            if suffix:                              # 12-hour clock
                hour = rng.randint(1, 12)
            else:                                   # 24-hour clock
                hour = rng.randint(0, 23)
            hour_s = f"{hour:02d}" if pad else str(hour)
            new = hour_s
            if min_s is not None:
                new += f":{rng.randint(0, 59):02d}"
            if suffix:
                new += space + suffix               # keep original spacing and case
            if new != m.group(0):
                return orig_value[:m.start()] + new + orig_value[m.end():]
        return orig_value
        
    def replace_numbers(self, value, slot, rng):
        if not isinstance(value, str):
            return value
        if slot in ("time", "arriveby", "leaveat"):
            return self.sample_times(value, rng)
        m = _NUM_RE.search(value)
        if not m:
            return value                            # nothing numeric to replace
        old = m.group(0)
        lo, hi = NUM_RANGES.get(slot, (10 ** (len(old) - 1) if len(old) > 1 else 1, 10 ** len(old) - 1))
        if lo == hi:
            return value
        for _ in range(20):
            new = str(rng.randint(lo, hi))
            if new != old:
                return value[:m.start()] + new + value[m.end():]
        return value

    def _augment_value(self, slot, value, domain,rng):
        if not isinstance(value, str) or value.strip().lower() in SPECIAL_VALUES:
            return value

        
        has_digit = bool(_NUM_RE.search(value))
        if self.augment_names and slot in self.names_keys:
            return self.replace_categorical(value, slot, domain, rng)
        if self.augment_categorical and slot in self.categorical_keys:
            return self.replace_categorical(value, slot, domain, rng)
        if self.augment_numbers and slot in self.numbers_keys:
            return self.replace_numbers(value, slot, rng)
        if self.augment_numbers and self.any_numbers and has_digit:
            return self.replace_numbers(value, slot, rng)
        if self.augment_categorical and self.any_categorical and not has_digit \
                and slot in self.val_ontology:
            return self.replace_categorical(value, slot, domain, rng)
        return value

    def augment_slots(self, slots, rng):
        """slots: {domain: {slot: value}} -> (new_slots, replacements {old_value: new_value})"""
        new_slots, replacements = {}, {}
        for domain, items in slots.items():
            new_slots[domain] = {}
            for slot, value in items.items():
                key = value.lower() if isinstance(value, str) else value
                if key in replacements:                 # same surface value -> same replacement in this turn
                    new = replacements[key]
                else:
                    new = self._augment_value(slot, value, domain, rng)
                    if new != value and isinstance(value, str):
                        replacements[key] = new
                        if slot in TIME_SLOTS:               # "7 pm" in the slot, "7 p.m." / "7pm" in the text
                            for k, v in _time_variants(value, new).items():
                                replacements.setdefault(k, v)
                new_slots[domain][slot] = new
        return new_slots, replacements       

    def augment_turn(self, original_turn: dict, context, whole_item, rng=None):
        rng = rng or self.rng
        agent_text = whole_item["agent_text"]
        raw_slots = original_turn.get("slots")
        slots = ast.literal_eval(raw_slots) #if isinstance(raw_slots, str) and raw_slots.strip() else raw_slots
        if not slots:
            return dict(original_turn), context, agent_text

        new_slots, replacements = self.augment_slots(slots, rng)
        if not replacements:
            return dict(original_turn), context, agent_text

        temp = dict(original_turn)                      # keep any other keys
        temp["slots"] = str(new_slots)                  # same format the data uses (literal_eval-able)
        temp["label"] = _replace_text(str(original_turn["label"]), replacements)
        # print("ORIGINAL", original_turn)
        # print("ORIGINAL CONTEXT", context)
        # print("ORIGINAL AGENT", agent_text)
                
                
        # print("AUGMENTED", temp)
        context = _replace_text(context, replacements)
        agent_text = _replace_text(agent_text, replacements)
        # print("AUGMENTED context", context)
        # print("AUGMENTED AGENT", agent_text)
                
        return temp, context, agent_text
