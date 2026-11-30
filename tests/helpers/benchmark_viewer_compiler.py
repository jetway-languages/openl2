"""Compare a frozen compiler/course with current matching and closure, field by field.

Run the same script with PYTHONPATH pointing at the frozen or current package.
Reference chart memoization only reuses identical grammar/text/facts/anchor inputs;
it does not change candidate generation, preparation, or validation.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path

from openl2.courses.analysis_store import address_for_material
from openl2.courses.annotation_normalization import AnnotationNormalizer
from openl2.courses.construction_matching import Resolver
from openl2.courses.derivation_validation import material_fields
from openl2.courses.material_context import material_context, material_context_session
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation
from openl2.courses.task_files import task_document_payload
from openl2.courses.viewer.builder import _workspace_from_path

try:
    from openl2.courses.compiler_cache import CompilerCache
except ImportError:  # The frozen reference predates the cache module.
    CompilerCache = None


def resume_output(path, expected=None):
    """Verify and consume the completed reference prefix before resuming."""
    valid, rows = [], []
    for line in path.read_text().splitlines(keepends=True):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if expected is not None:
            previous = next(expected, None)
            if previous is None or json.loads(previous) != row:
                raise AssertionError(f"Resumed output differs from reference at field {len(rows) + 1}")
        valid.append(line)
        rows.append(row)
    path.write_text(''.join(valid))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-memo', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    cache = None
    if args.cache:
        if CompilerCache is None:
            raise ValueError('The reference compiler does not support persistent caching')
        cache = CompilerCache(args.cache)
    counts = {'fields': 0, 'reference_hits': 0}
    if args.reference_memo:
        original_init = AnnotationNormalizer.__init__
        catalogs = {}

        def initialize(self, inventory):
            identity = id(inventory)
            if identity not in catalogs:
                original_init(self, inventory)
                catalogs[identity] = self.catalog
            else:
                self.catalog = catalogs[identity]
        AnnotationNormalizer.__init__ = initialize
        original = Resolver.resolve
        memo = OrderedDict()

        def resolve(self, text, *, include_chart=False, lexical_anchors=()):
            facts = getattr(self.nlp, 'analyses', {}).get(text)
            identity = (id(self.templates), text, facts.model_dump_json() if facts else None,
                        self.linguistic, getattr(self.nlp, 'logical', False), tuple(lexical_anchors))
            if identity in memo:
                counts['reference_hits'] += 1
                result = memo[identity]
                memo.move_to_end(identity)
            else:
                result = original(self, text, include_chart=True, lexical_anchors=lexical_anchors)
                memo[identity] = result
                if len(memo) > 256:
                    memo.popitem(last=False)
            result = result.copy()
            if not include_chart:
                result.pop('chart', None)
            return result
        Resolver.resolve = resolve
    course = _workspace_from_path(args.course)
    expected = args.compare.open() if args.compare else None
    start = time.perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = []
    if args.resume and args.output.exists():
        completed = resume_output(args.output, expected)
        counts['fields'] = len(completed)
    position = 0
    with args.output.open('a' if args.resume else 'w') as output:
        for level in course.level_names:
            kwargs = {'compiler_cache': cache} if cache is not None else {}
            session = material_context_session(course, level, **kwargs)
            for source in session.sources.values():
                for lesson in task_document_payload(source.document)['lessons']:
                    for item in lesson.get('exercises', [lesson]):
                        for field, annotation, container in material_fields(item):
                            position += 1
                            address = address_for_material(level, source.task_id, lesson, field, container, item.get('id', ''))
                            if position <= len(completed):
                                if completed[position - 1]['address'] != address.model_dump(mode='json'):
                                    raise AssertionError(f'Resumed corpus address changed at field {position}')
                                continue
                            material = material_context(course, address, _session=session)
                            inputs = {'level': level, 'analysis': material.facts.analysis, 'prepared': material.available | material.focus,
                                          'required': material.focus, 'previously_taught': material.available,
                                          'concept_occurrences': material.occurrences, '_matcher': session.matcher(material.facts)}
                            proposals = propose_material_annotations(session.context.target_inventory, material.text, **inputs)
                            selected = validate_material_derivation(session.context.target_inventory, annotation, **inputs)
                            data = proposals.model_dump(mode='json')
                            data['candidates'].sort(key=lambda c: c['annotated_text'])
                            # Report sets in deterministic order; ordering is a UI ranking, not a judgment.
                            row = {'address': address.model_dump(mode='json'), 'proposals': data, 'selected': selected.model_dump(mode='json')}
                            line = json.dumps(row, ensure_ascii=False, sort_keys=True)
                            output.write(line + '\n')
                            if expected:
                                previous = json.loads(next(expected))
                                if previous != row:
                                    raise AssertionError(f"Compiler/closure difference at {address.model_dump()}")
                            counts['fields'] += 1
                            if counts['fields'] % 50 == 0:
                                print(json.dumps({**counts, 'seconds': round(time.perf_counter() - start, 3)}), flush=True)
    if position != counts['fields']:
        raise AssertionError('Resumed output has more fields than the current corpus')
    if expected:
        if next(expected, None) is not None:
            raise AssertionError('Reference has extra fields')
        expected.close()
    print(json.dumps({**counts, 'seconds': round(time.perf_counter() - start, 3), 'cache': dict(cache.stats) if cache else {}, 'equivalent': bool(args.compare)}), flush=True)


if __name__ == '__main__':
    main()
