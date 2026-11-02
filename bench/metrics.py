"""Quality metrics of CacheBlend §7.1, copied from CB example/utils.py (@ 55ad026).

F1 (utils.py:18-79): token-level F1 over the *model tokenizer's* tokens of the normalized strings. CB drops
the first id because the Mistral tokenizer prepends BOS (utils.py:59-60); the Qwen3 tokenizer called with
add_special_tokens=False adds nothing, so nothing is dropped here.
ROUGE-L (utils.py:81-84): rouge_score rougeL F-measure with stemming.
"""
import collections
import re
import string


def parse_generation(s):  # utils.py:18-24
    s = s.lstrip("\n").split("\n")[0]
    if s.startswith("Yes") or s.startswith("yes"):
        s = "Yes"
    elif s.split() and ((s.split()[0]).startswith("No") or (s.split()[0]).startswith("no")):
        s = "No"
    return s


def normalize_answer(s):  # utils.py:26-40
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_f1(a_pred, a_gold, tokenizer):  # utils.py:57-79
    a_pred = parse_generation(a_pred)
    gold = tokenizer.encode(normalize_answer(a_gold), add_special_tokens=False)
    pred = tokenizer.encode(normalize_answer(a_pred), add_special_tokens=False)
    common = collections.Counter(gold) & collections.Counter(pred)
    same = sum(common.values())
    if len(gold) == 0 or len(pred) == 0:
        return int(gold == pred)
    if same == 0:
        return 0
    p, r = same / len(pred), same / len(gold)
    return 2 * p * r / (p + r)


def f1_max(pred, answers, tokenizer):  # CB blend_musique.py:114: max over gold answers
    return max(compute_f1(pred, a, tokenizer) for a in answers)


def rouge_l(pred, gold):  # utils.py:81-84
    from rouge_score import rouge_scorer
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True).score(gold, pred)["rougeL"].fmeasure


def score(row, pred, tokenizer):
    if row["metric"] == "f1":
        return f1_max(pred, row["answers"], tokenizer)
    gold = row["answers"] if isinstance(row["answers"], str) else row["answers"][0]
    return rouge_l(pred, gold)
