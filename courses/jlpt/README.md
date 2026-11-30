# JLPT Course (N5–N1)

This course provides a five-band **Japanese-Language Proficiency Test (JLPT N5–N1)** progression authored in OpenL2 against the shared Japanese language library (`libraries/ja-jp/`).

## Leveling & Proficiency Scale Mapping

Each band declares its numeric `proficiency_range` on OpenL2's canonical `0–100` scale, aligned with the **December 2025 official Japan Foundation / JEES JLPT ↔ CEFR reference mapping**:

| JLPT Band | OpenL2 Score (`0–100`) | Official CEFR Reference (Reception) | Communicative Focus |
| --- | --- | --- | --- |
| `n5` | `0–20` | A1 | Basic polite greetings, introductions, shopping, routines, directions, simple plans |
| `n4` | `20–35` | A2 | Everyday requests/rules, past experiences, advice, health/appointments, travel planning |
| `n3` | `35–55` | High A2 – B1 | Opinions, workplace/service interactions, causes/habits, passive/causative, conjecture |
| `n2` | `55–75` | High B1 – B2 | Business keigo, proposals/negotiation, news/trend analysis, complaints, evidence-based debate |
| `n1` | `75–92` | High B2 – C1 | Editorials & policy critique, formal concessions/necessity, research verification, strategy |

## Reference Sources

- **Communicative outcomes (`level.yaml`):** Derived from the Agency for Cultural Affairs (Bunkacho) *Reference Framework for Japanese Language Education* (日本語教育の参照枠, 2021), the Japan Foundation *JF Standard for Japanese-Language Education* (Minna no Can-do), and the official *JLPT Can-do Self-Evaluation List* (`jlpt.jp`).
- **Grammar & vocabulary alignment (`grammar_spine.md` & `libraries/ja-jp/`):** Cross-referenced against **OpenJLPT** (`CC BY-SA 4.0`, 526 grammar points and 7,811 vocabulary items across N5–N1).

## Structure

- `course.yaml` — Course metadata (`ja-jp`, `jlpt`, ordered `n5` → `n1`, `uses_library: ja-jp@^1.0`).
- `local_concepts.yaml` — Course-level support-only glue concepts.
- `grammar_spine.md` — Band-by-band grammar progression mapped to all 144 Skill Concept IDs in `libraries/ja-jp/skills/*.yaml` (with Stanza `ja` UD patterns on all applicable constructions).
- `n5/` … `n1/` — 72 tasks total (23 N5, 22 N4, 10 N3, 8 N2, 9 N1) teaching 144/144 grammar skills, 28/28 communicative expressions, and 1,641 curated lexical concepts (1,813 total taught concepts) across speaking (`perform` / `role_play`), `reading`, `listening`, `writing`, and thematic lexical `expansion` lessons.

## Validation

From `openl2/`:

```bash
PYTHONPATH=src python -m openl2.courses.cli validate courses/jlpt --scope all
```
