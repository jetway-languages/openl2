"""Small closed Mandarin construction probes, independent of course migration."""

from __future__ import annotations

import json

from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.material_derivations import propose_material_annotations


def classifier_inventory():
    return CourseInventoryAuthoringSource.model_validate({
        'course': 'classifier-test', 'language': 'zh-cn', 'concept_sets': [
            {'name': '数量', 'kind': 'lexical', 'concepts': [{'id': 'three', 'text': '三', 'sense': '表示二加一所得的数'}]},
            {'name': '书本名词', 'kind': 'lexical', 'concepts': [{'id': 'book', 'text': '书', 'sense': '供阅读的成册文字材料'}]},
            {'name': '饮品名词', 'kind': 'lexical', 'concepts': [{'id': 'tea', 'text': '茶', 'sense': '用茶叶泡成的饮品'}]},
            {'name': '书册量词', 'kind': 'skill', 'skill': {'type': 'function_words'}, 'concepts': [
                {'id': 'book-classifier', 'text': '本', 'sense': '用于计算书册的量词'}]},
            {'name': '饮品量词', 'kind': 'skill', 'skill': {'type': 'function_words'}, 'concepts': [
                {'id': 'cup-classifier', 'text': '杯', 'sense': '用于计算杯装饮品的量词'}]},
            {'name': '同形词', 'kind': 'lexical', 'concepts': [
                {'id': 'basis', 'text': '本', 'sense': '事物的根源或基础'}]},
            {'name': '数量名词短语', 'templates': [
                {'text': '<数量><书册量词><书本名词>'}, {'text': '<数量><饮品量词><饮品名词>'}]},
        ]}).compile()


def run_probes(*, validation_closure="strict"):
    inventory = classifier_inventory()
    graph = ProviderGraph(inventory)
    results = []
    for text, expected in [('三本书。', True), ('三杯茶。', True), ('三杯书。', False), ('三本茶。', False), ('书三本。', False)]:
        result = propose_material_annotations(inventory, text, prepared=set(graph.concepts), validation_closure=validation_closure)
        results.append({'text': text, 'expected_connected': expected, 'validation_state': result.state,
                        'valid_candidates': result.valid_candidate_count, 'root_state': result.experimental_root_state,
                        'connected_candidates': result.valid_connected_candidate_count,
                        'search_truncated': result.search_truncated})
    return results


if __name__ == '__main__':
    print(json.dumps(run_probes(), ensure_ascii=False, indent=2))
