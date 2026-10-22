"""Fit decisions on inner-training predictions, never outer validation labels."""
import numpy as np
from sklearn.metrics import f1_score, accuracy_score


LABEL_METRICS = {'f1', 'macro_f1', 'weighted_f1', 'accuracy'}


def label_score(context, truth, labels):
    metric = context['metric']
    if metric == 'accuracy':
        return float(accuracy_score(truth, labels))
    if metric == 'f1':
        return float(f1_score(truth, labels, average='binary', pos_label=context['positive_class'], zero_division=0))
    return float(f1_score(truth, labels, labels=context['classes'],
                          average='macro' if metric == 'macro_f1' else 'weighted', zero_division=0))


def tune_decision(context, truth, probabilities, classes):
    classes = np.asarray(classes)
    weights = np.ones(len(classes))
    initial = label_score(context, truth, classes[np.argmax(probabilities, axis=1)])
    best, threshold = initial, None
    if context['metric'] == 'f1':
        # Exact binary F1 at every distinct probability: O(n log n), including ties.
        positive = list(classes).index(context['positive_class'])
        scores = probabilities[:, positive]
        order = np.argsort(-scores, kind='stable')
        truth_positive = np.asarray(truth) == context['positive_class']
        cumulative = np.cumsum(truth_positive[order])
        ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order)-1]
        values = 2*cumulative[ends]/np.maximum(1, truth_positive.sum()+ends+1)
        winner = int(np.argmax(values))
        if values[winner] > best+1e-6:
            best, threshold = float(values[winner]), float(scores[order[ends[winner]]])
    else:
        for _ in range(2):
            for j in range(len(classes)):
                winner = weights[j]
                for multiplier in [.5, .75, 1., 1.5, 2., 3.]:
                    candidate = weights.copy()
                    candidate[j] = multiplier
                    score = label_score(context, truth, classes[np.argmax(probabilities*candidate, axis=1)])
                    if score > best+1e-6:
                        best, winner = score, multiplier
                weights[j] = winner
    info = {'metric': context['metric'], 'rows': len(truth), 'initial_score': initial, 'tuned_score': best,
            'threshold': threshold, 'positive_class': context.get('positive_class'),
            'weights': {str(c): float(w) for c, w in zip(classes, weights)}}
    if context['metric'] == 'macro_f1':
        info.update(initial_macro_f1=initial, tuned_macro_f1=best)
    return weights, threshold, info
