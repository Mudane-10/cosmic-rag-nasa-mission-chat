import math
import re
from typing import Dict, Any, Optional

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def _normalize_text(text: str) -> str:
    return str(text).strip()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", _normalize_text(text).lower())


def _simple_relevancy(question: str, answer: str) -> float:
    """
    Cheap local fallback: overlap of question words found in answer.
    Score range: 0..1
    """
    q_words = set(_tokenize(question))
    a_words = set(_tokenize(answer))

    if not q_words:
        return 0.0

    return len(q_words & a_words) / len(q_words)


def _token_precision(reference_text: str, predicted_text: str) -> float:
    """
    Traditional precision-style metric:
    how much of the answer is supported by the reference text.
    Score range: 0..1
    """
    ref_words = set(_tokenize(reference_text))
    pred_words = _tokenize(predicted_text)

    if not pred_words:
        return 0.0
    if not ref_words:
        return 0.0

    matched = sum(1 for word in pred_words if word in ref_words)
    return matched / len(pred_words)


def _bleu_score(reference_text: str, predicted_text: str) -> float:
    """
    Traditional BLEU metric using a single reference.
    Score range: 0..1
    """
    reference_tokens = _tokenize(reference_text)
    predicted_tokens = _tokenize(predicted_text)

    if not reference_tokens or not predicted_tokens:
        return 0.0

    smoothie = SmoothingFunction().method1
    return float(
        sentence_bleu(
            [reference_tokens],
            predicted_tokens,
            smoothing_function=smoothie,
        )
    )


def evaluate_answer(
    question: str,
    context,
    answer: str,
    reference_answer: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate a (question, context, answer) triple with RAGAS plus traditional metrics.

    Args:
        question: user query
        context: retrieved context string or list of strings
        answer: model-generated answer
        reference_answer: optional expected/ground-truth answer for BLEU comparison

    Returns:
        dict with:
        - answer_relevancy
        - faithfulness
        - precision
        - bleu
        - optional error
    """
    if not question or not answer or context is None:
        return {"error": "question, context, and answer must be provided"}

    if isinstance(context, list):
        context_text = "\n".join(str(x) for x in context if x)
    else:
        context_text = str(context)

    if not context_text.strip():
        return {"error": "context must be non-empty"}

    data = {
        "question": [str(question)],
        "answer": [str(answer)],
        "contexts": [[context_text]],
    }

    ds = Dataset.from_dict(data)

    # Precision uses retrieved context as reference/support text
    precision_score = _token_precision(context_text, answer)

    # BLEU prefers a reference answer; if not available, fall back to context
    bleu_reference = reference_answer if reference_answer else context_text
    bleu_score = _bleu_score(bleu_reference, answer)

    try:
        result = evaluate(ds, metrics=[answer_relevancy, faithfulness])

        answer_rel = float(result["answer_relevancy"][0])
        faithful = float(result["faithfulness"][0])

        if math.isnan(answer_rel):
            answer_rel = 0.0
        if math.isnan(faithful):
            faithful = 0.0

        backup_rel = _simple_relevancy(str(question), str(answer))
        if answer_rel == 0.0 and backup_rel > 0.0:
            answer_rel = backup_rel

        return {
            "answer_relevancy": float(answer_rel),
            "faithfulness": float(faithful),
            "precision": float(precision_score),
            "bleu": float(bleu_score),
        }

    except Exception as e:
        backup_rel = _simple_relevancy(str(question), str(answer))
        return {
            "answer_relevancy": float(backup_rel),
            "faithfulness": 0.0,
            "precision": float(precision_score),
            "bleu": float(bleu_score),
            "error": f"Evaluation failed: {str(e)}",
        }


def evaluate_response_quality(
    question: str,
    context,
    answer: str,
    reference_answer: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Wrapper function expected by chat.py.
    """
    return evaluate_answer(question, context, answer, reference_answer)