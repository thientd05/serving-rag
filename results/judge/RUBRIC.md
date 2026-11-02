# Judging rubric (LLM-as-judge for RAG QA answers, 2026-10-17)

Purpose: decide whether a model's short answer to a multi-hop question means the same thing as the reference
(gold) answer. The judge does NOT know which system produced an answer (blinded). The gold answer list is the
reference: judge equivalence to it, do not re-answer the question from your own knowledge and do not override gold.

Input line: {"k": id, "question": ..., "gold": [aliases...], "answer": model answer (first line)}
Output line: {"k": id, "v": 1 or 0, "note": "<=12 words, only when the call is borderline"}

v = 1 (correct) when the answer identifies the same entity / value / date / yes-no as at least one gold alias:
- aliases, abbreviations, transliterations, missing or extra titles, and harmless extra context are fine
  ("Exeter College, Oxford" for gold "Exeter College"; "USA" for "United States"; "Sept 3, 1902" for "3 September 1902");
- an answer that contains the gold entity plus a short qualifier is fine as long as it commits to it.

v = 0 (incorrect) when:
- it names a different entity or value, or a broader/narrower one that does not pin down the gold
  ("Oxford" for gold "Exeter College"; "1990s" for "1995"; "Ohio" for "Cleveland");
- it hedges between several candidates, refuses, says the passages do not say, or is empty;
- yes/no questions: the polarity differs from gold;
- it is self-contradictory or only restates the question.

## Clarifications v2 (adjudication pass, 2026-10-17)

The first pass (8 parallel judges) disagreed on recurring borderline types. These rules override the text above:

1. **Narrower place inside the gold place** ("Spoleto" / "Forli" for gold "Italy"; "Cape Verde" for "central Atlantic
   Ocean"; "Yildiz Palace" or "Kurucesme, Istanbul" for "Constantinople"): v = 1 when the answer clearly lies within
   the gold place, unless the question asks for a specific administrative level (county, district, state, country)
   and the answer gives a different level (then v = 0, e.g. "Corfe Mullen" for gold district "East Dorset").
2. **Broader place or value** ("Oxfordshire" for "Goring-on-Thames"; a year for a full date; "1960s" for a span): v = 0.
3. **Several candidates** when the question expects one ("Allahabad University, Oxford University";
   "Mido and Silvio Vella"): v = 0, even if one candidate is the gold. If the question itself asks for several items,
   judge the set.
4. **Yes/no gold**: v = 1 only if the answer explicitly states or plainly entails the gold polarity in words about
   the comparison ("Both films are British" for yes). A bare entity ("United Kingdom", "American") is v = 0.
5. **Historic / modern names** of the same entity ("Istanbul" for "Constantinople", "Holyrood" for the Scottish
   Parliament Building, regnal numbers, spelling variants): v = 1.
6. **Category without the specific item** ("Academy Award nomination" for "nominated for Best Supporting Actor";
   "Socialist Party" for "Socialist Party of America"): v = 0.
7. **Answer commits to another entity** and mentions the gold only as context ("Frederick Douglass (married to Helen
   Pitts Douglass)"): v = 0. Truncated answers that do not name an entity: v = 0. A comparison answer that names the
   gold but states the opposite relation: v = 0.
