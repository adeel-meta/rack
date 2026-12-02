from typing import Any, Dict, List

from app.schemas import GroundTruthItem


def evaluate_pilot_acceptance_metrics(items: List[GroundTruthItem]) -> Dict[str, Any]:
    """
    Computes the 5 mandatory SOW Section 12 Acceptance & Performance Validation metrics:
    - Event Precision = TP / (TP + FP)
    - Event Recall = TP / (TP + FN)
    - Attribution Accuracy = Correctly Attributed Events / Total Attributed Events
    - False Attribution Rate = Wrongly Attributed Events / Total Events
    - INCONCLUSIVE Rate = INCONCLUSIVE Events / Total Events
    """
    if not items:
        return {
            "total_evaluated": 0,
            "event_precision": None,
            "event_recall": None,
            "attribution_accuracy": None,
            "false_attribution_rate": None,
            "inconclusive_rate": None,
        }

    total = len(items)
    tp = 0
    fp = 0
    fn = 0
    attributed_total = 0
    correctly_attributed = 0
    wrongly_attributed = 0
    inconclusive_count = 0

    for item in items:
        if item.predicted_outcome == "INCONCLUSIVE":
            inconclusive_count += 1

        if item.predicted_outcome == item.expected_outcome and item.predicted_outcome in ("RESTORED", "NON_COMPLIANT"):
            tp += 1
        elif item.predicted_outcome in ("RESTORED", "NON_COMPLIANT") and item.predicted_outcome != item.expected_outcome:
            fp += 1
        elif item.expected_outcome in ("RESTORED", "NON_COMPLIANT") and item.predicted_outcome == "INCONCLUSIVE":
            fn += 1

        if item.predicted_member_id:
            attributed_total += 1
            if item.predicted_member_id == item.expected_member_id:
                correctly_attributed += 1
            else:
                wrongly_attributed += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    attr_acc = correctly_attributed / attributed_total if attributed_total > 0 else 1.0
    false_attr_rate = wrongly_attributed / total if total > 0 else 0.0
    inconclusive_rate = inconclusive_count / total if total > 0 else 0.0

    return {
        "total_evaluated": total,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "event_precision": round(precision, 4),
        "event_recall": round(recall, 4),
        "attribution_accuracy": round(attr_acc, 4),
        "false_attribution_rate": round(false_attr_rate, 4),
        "inconclusive_rate": round(inconclusive_rate, 4),
    }
