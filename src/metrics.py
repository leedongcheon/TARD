"""Answer extraction / hit metrics."""
import re


def extract_ans_lines(text: str):
    lines = [ln.strip() for ln in text.splitlines()]
    outs = []
    for ln in lines:
        if ln.lower().startswith("ans:"):
            outs.append(ln[len("ans:"):].strip())
    if not outs and text.strip():
        outs = [text.strip()]
    return outs


def normalize_answer(text):
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text


def compute_hit_score(prediction_text, ground_truth_list):
    pred_answers = extract_ans_lines(prediction_text)
    if len(pred_answers) == 0:
        return 0.0
    pred_set = {normalize_answer(a) for a in pred_answers}
    gold_set = {normalize_answer(a) for a in ground_truth_list}
    if len(pred_set & gold_set) > 0:
        return 1.0
    return 0.0
