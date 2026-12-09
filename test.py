
    
  
"""Evaluate the saved Hygielia model on held-out messages, without training."""
import argparse
import csv
import json

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='./Hygielia_1.0')
    parser.add_argument('--test', default='data/test.csv')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    with open(args.test, encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    texts = [row['text'] for row in rows]
    labels = [int(row['label']) for row in rows]
    if not texts or any(label not in (0, 1) for label in labels):
        raise ValueError('Expected nonempty test data with binary labels 0 and 1.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device)
    model.eval()
    if model.config.num_labels != 2:
        raise ValueError('Expected a binary classification model.')
    predictions, scores = [], []
    with torch.inference_mode():
        for start in range(0, len(texts), args.batch_size):
            inputs = tokenizer(texts[start:start + args.batch_size],
                               padding=True, truncation=True, max_length=256,
                               return_tensors='pt').to(device)
            probabilities = model(**inputs).logits.float().softmax(dim=-1)
            predictions.extend(probabilities.argmax(dim=-1).cpu().tolist())
            scores.extend(probabilities[:, 1].cpu().tolist())
    print(f'Device: {device}\nTest examples: {len(texts)}')
    print(f'Accuracy: {accuracy_score(labels, predictions):.2%}')
    print(classification_report(labels, predictions, labels=[0, 1],
                                target_names=['NON_TOXIC', 'TOXIC'],
                                digits=4, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    print('Confusion matrix (rows actual, columns predicted):')
    print(f'[[{tn}, {fp}],\n [{fn}, {tp}]]')
    print(f'False positives: {fp}; false negatives: {fn}')
    print('\nPredictions:')
    for text, label, prediction, score in zip(texts, labels, predictions, scores):
        status = ('CORRECT' if label == prediction else
                  'FALSE_POSITIVE' if prediction == 1 else 'FALSE_NEGATIVE')
        print(f'{status} actual={label} predicted={prediction} '
              f'toxic_probability={score:.6f} text={json.dumps(text, ensure_ascii=False)}')


if __name__ == '__main__':
    main()

