"""Experimental English pilot: require a licensed root for each sentence.

Runs alongside current validation, without changing its acceptance policy.
Structural roots are retained as evidence even though annotation markup flattens
them. No generic concatenation root is invented. Sentence splitting here is a
bounded English pilot convention, not a multilingual sentence tokenizer.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from openl2.courses.composition_diagnostics import root_gaps
from openl2.courses.construction_matching import Resolver
from openl2.courses.inventory_models import CourseConceptSetInput
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.linguistic_analysis import LinguisticAnalysis, TextAnalyzer
from openl2.courses.material_derivations import _markup, validate_material_derivation

ROOT = Path(__file__).resolve().parents[2]


def speaking_bridge(source):
    """One explicit provider specialization and one structural composition."""
    revised = source.model_copy(deep=True)
    if any(group.name == "SpeakingStatement" for group in revised.concept_sets):
        return revised
    for payload in [
        {"name": "SpeakingVerb", "concepts": ["concept:speak-2bc005349b"]},
        {"name": "SpeakingPredicate", "concept_sets": [
            {"name": "Present simple conjugation", "slots": {"Verb": "SpeakingVerb"}},
        ]},
        {"name": "SpeakingStatement", "templates": ["<SpeakingPredicate> <Languages>"]},
    ]:
        revised.concept_sets.append(CourseConceptSetInput.model_validate(payload))
    return revised


def evaluate(source, baseline, analyses):
    inventory = source.compile()
    resolver = Resolver.from_inventory(inventory, TextAnalyzer(inventory.language, analyses), "a1")
    predictions = {}
    for text in dict.fromkeys(row["text"] for row in baseline):
        result = resolver.resolve(text)
        candidates = {}
        for nodes in result["solutions"]:
            annotation = _markup(text, result["tokens"], nodes)
            gaps = root_gaps(result["tokens"], nodes)
            previous = candidates.get(annotation)
            if previous is None or (previous["gaps"] and not gaps):
                candidates[annotation] = {
                    "annotation": annotation,
                    "gaps": gaps,
                    "roots": [{"ref": node.ref, "template": resolver.concepts[node.ref]["text"],
                               "span": [node.start, node.end]} for node in nodes],
                }
        predictions[text] = (result, list(candidates.values()))
    facts = {analysis.text: analysis for analysis in analyses}
    rows = []
    for row in baseline:
        result, candidates = predictions[row["text"]]
        valid = []
        rooted_rejections = []
        for candidate in candidates:
            checked = validate_material_derivation(
                inventory, candidate["annotation"], level="a1", analysis=facts[row["text"]],
                prepared=set(row["previously_taught"]) | set(row["focus"]), required=set(row["focus"]),
                previously_taught=set(row["previously_taught"]),
            )
            if not checked.issues:
                valid.append(candidate)
            elif not candidate["gaps"]:
                rooted_rejections.append({"annotation": candidate["annotation"], "issues": [issue.model_dump() for issue in checked.issues]})
        rooted = [candidate for candidate in valid if not candidate["gaps"]]
        state = "unresolved" if not rooted else "unique" if len(rooted) == 1 and not result["diagnostics"]["truncated"] else "ambiguous"
        rows.append({
            "task": row["task"], "exercise_id": row["exercise_id"], "text": row["text"],
            "state": state, "valid_before_root_check": len(valid), "valid_rooted": len(rooted),
            "search_truncated": result["diagnostics"]["truncated"], "rooted_candidates": rooted,
            "rooted_rejections": rooted_rejections,
            "disconnected_candidates": [candidate for candidate in valid if candidate["gaps"]],
        })
    return {"counts": dict(Counter(row["state"] for row in rows)), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--analyses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = load_inventory(ROOT / "tests/fixtures/courses/construction-pilot")
    rows = json.loads(args.baseline.read_text())["modes"]["templates_spacy"]["rows"]
    analyses = [LinguisticAnalysis.model_validate(data) for data in json.loads(args.analyses.read_text())]
    current = evaluate(source, rows, analyses)
    bridged_source = speaking_bridge(source)
    existing_names = {group.name for group in source.concept_sets}
    bridge_groups = [group for group in bridged_source.concept_sets if group.name not in existing_names]
    report = {
        "scope": f"{len(rows)} adapted pilot occurrences; experimental English sentence-root check, not the save policy or blind accuracy",
        "inventory_source": source.model_dump(mode="json", exclude_none=True),
        "baseline_digest": sha256(args.baseline.read_bytes()).hexdigest(),
        "analyses_digest": sha256(args.analyses.read_bytes()).hexdigest(),
        "current_inventory": current,
        "with_speaking_bridge": evaluate(bridged_source, rows, analyses) if bridge_groups else current,
        "speaking_bridge": [group.model_dump(mode="json", exclude_none=True) for group in bridge_groups],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for key in ("current_inventory", "with_speaking_bridge"):
        print(key, report[key]["counts"], flush=True)


if __name__ == "__main__":
    main()
