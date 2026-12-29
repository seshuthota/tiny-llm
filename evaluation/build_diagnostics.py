"""Build and validate 200 single-token narrative-completion diagnostic pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer


def generate_candidate_pairs() -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []

    # 1. Entity / object tracking (50 pairs)
    names = ["Mia", "Sam", "Lily", "Ben", "Emma", "Tom", "Anna", "Leo", "Max", "Lucy"]
    colors = [("red", "blue"), ("blue", "green"), ("green", "yellow"), ("yellow", "red"), ("big", "small")]
    objects = ["ball", "hat", "cup", "box", "book", "toy", "car", "dog", "cat", "bird"]
    containers = ["box", "bag", "basket", "room", "yard"]
    idx = 0
    for name in names:
        for c_clean, c_corr in colors:
            obj = objects[idx % len(objects)]
            cont = containers[idx % len(containers)]
            idx += 1
            pairs.append(
                {
                    "id": f"entity_{idx:03d}",
                    "category": "entity_tracking",
                    "clean_prompt": f"{name} has a {c_clean} {obj}. {name} puts the {obj} in a {cont}. Later, {name} opens the {cont} and sees the",
                    "corrupted_prompt": f"{name} has a {c_corr} {obj}. {name} puts the {obj} in a {cont}. Later, {name} opens the {cont} and sees the",
                    "target": f" {c_clean}",
                    "distractor": f" {c_corr}",
                }
            )

    # 2. Pronoun resolution (50 pairs)
    female = ["Mia", "Lily", "Emma", "Anna", "Lucy", "Sara", "Mom", "Maya", "Kate", "Amy"]
    male = ["Sam", "Ben", "Tom", "Leo", "Max", "Jack", "Dad", "Tim", "Bob", "Dan"]
    actions = [
        ("was very happy, so", "smiled at the", "she", "he"),
        ("felt very tired, so", "went to", "she", "he"),
        ("was hungry, so", "ate a", "she", "he"),
        ("saw a dog, so", "ran to", "she", "he"),
        ("found a toy, so", "played with", "she", "he"),
    ]
    idx = 0
    for f_name, m_name in zip(female, male):
        for setup, _tail, p_f, p_m in actions:
            idx += 1
            if idx % 2 == 1:
                pairs.append(
                    {
                        "id": f"pronoun_{idx:03d}",
                        "category": "pronoun_resolution",
                        "clean_prompt": f"One day, {f_name} {setup}",
                        "corrupted_prompt": f"One day, {m_name} {setup}",
                        "target": f" {p_f}",
                        "distractor": f" {p_m}",
                    }
                )
            else:
                pairs.append(
                    {
                        "id": f"pronoun_{idx:03d}",
                        "category": "pronoun_resolution",
                        "clean_prompt": f"One day, {m_name} {setup}",
                        "corrupted_prompt": f"One day, {f_name} {setup}",
                        "target": f" {p_m}",
                        "distractor": f" {p_f}",
                    }
                )

    # 3. Causal continuation (50 pairs)
    causal_templates = [
        ("The cup fell on the floor and", "The bird spread its wings and", " broke", " flew"),
        ("It started to rain, so the grass got", "The sun was hot, so the grass got", " wet", " dry"),
        ("The boy was very cold, so he put on his", "The boy was very hot, so he took off his", " coat", " hat"),
        ("The girl was very hungry, so she wanted to", "The girl was very sleepy, so she wanted to", " eat", " sleep"),
        ("The ice cream sat in the sun and began to", "The water was in the cold and began to", " melt", " freeze"),
        ("The night was very dark, so Mom turned on the", "The room was very bright, so Mom turned off the", " light", " sun"),
        ("The dog was very dirty, so they gave it a", "The dog was very hungry, so they gave it a", " bath", " bone"),
        ("The baby was crying, so Dad tried to make her", "The baby was happy, so Dad saw her", " smile", " cry"),
        ("The wind blew hard and the leaves began to", "The rain fell hard and the water began to", " fall", " jump"),
        ("The fire was very hot, so it could", "The snow was very cold, so it could", " burn", " snow"),
    ]
    prefixes = ["Once upon a time, ", "One morning, ", "Yesterday, ", "In the park, ", "At home, "]
    idx = 0
    for pref in prefixes:
        for clean_s, corr_s, tgt, dist in causal_templates:
            idx += 1
            pairs.append(
                {
                    "id": f"causal_{idx:03d}",
                    "category": "causal_continuation",
                    "clean_prompt": f"{pref}{clean_s}",
                    "corrupted_prompt": f"{pref}{corr_s}",
                    "target": tgt,
                    "distractor": dist,
                }
            )

    # 4. Narrative / attribute consistency (50 pairs)
    attr_templates = [
        ("The tiny mouse was afraid of the big", "The big cat chased the tiny", " cat", " mouse"),
        ("The fish swam happily in the deep", "The bird flew happily in the blue", " water", " sky"),
        ("The bright sun was shining in the", "The silver moon was glowing in the", " morning", " night"),
        ("The dog wagged its tail and gave a loud", "The cat sat down and gave a soft", " bark", " meow"),
        ("The baker made a sweet cake in the", "The farmer grew green corn in the", " kitchen", " garden"),
        ("The bunny had long ears and loved to", "The frog sat on a log and loved to", " hop", " swim"),
        ("The snowman was made of cold white", "The sandcastle was made of warm yellow", " snow", " sand"),
        ("The king wore a shiny gold", "The boy wore a warm red", " crown", " hat"),
        ("The tree had many green", "The flower had many pink", " leaves", " birds"),
        ("The duck swam in the pond and said", "The cow stood in the field and said", " quack", " moo"),
    ]
    idx = 0
    for pref in prefixes:
        for clean_s, corr_s, tgt, dist in attr_templates:
            idx += 1
            pairs.append(
                {
                    "id": f"attr_{idx:03d}",
                    "category": "narrative_consistency",
                    "clean_prompt": f"{pref}{clean_s}",
                    "corrupted_prompt": f"{pref}{corr_s}",
                    "target": tgt,
                    "distractor": dist,
                }
            )

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & validate 200 diagnostic pairs")
    parser.add_argument("--tokenizer", default="data/artifacts/tokenizer.json")
    parser.add_argument("--output", default="evaluation/diagnostics_data.json")
    args = parser.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    candidates = generate_candidate_pairs()
    validated = []
    skipped = []

    for item in candidates:
        t_ids = tok.encode(item["target"]).ids
        d_ids = tok.encode(item["distractor"]).ids
        if len(t_ids) == 1 and len(d_ids) == 1 and t_ids[0] != d_ids[0]:
            validated.append(
                {
                    **item,
                    "target_id": t_ids[0],
                    "distractor_id": d_ids[0],
                }
            )
        else:
            skipped.append((item["id"], item["target"], t_ids, item["distractor"], d_ids))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(validated, indent=2) + "\n")
    print(f"Validated {len(validated)}/{len(candidates)} single-token diagnostic pairs -> {out}")
    if skipped:
        print(f"Skipped {len(skipped)} multi-token pairs (first 5): {skipped[:5]}")


if __name__ == "__main__":
    main()
