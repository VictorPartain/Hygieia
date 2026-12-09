
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)

MODEL_NAME = "distilbert/distilbert-base-uncased"
SAVE_PATH = "./Hygielia_1.0"


#check if has gpu
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

dataset = load_dataset(
    "csv",
    data_files={
        "train": "data/tox.csv",
        "validation": "data/validation.csv"
    }
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenize dataset
def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=256
    )

dataset = dataset.map(tokenize, batched=True)
dataset = dataset.rename_column("label", "labels")

# Classification labels
id2label = {
    0: "NON_TOXIC",
    1: "TOXIC"
}

label2id = {value: key for key, value in id2label.items()}

# Load pretrained model from HF
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2,
    id2label=id2label, label2id=label2id
)

training_args = TrainingArguments(
    output_dir="./checkpoints",
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=153,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=2,
    logging_steps=10,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=42
)

# Automatically pad each batch
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Calculate validation accuracy
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    accuracy = (predictions == labels).mean()
    return {"accuracy": float(accuracy)}

# Create trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

print(f"Training on: {trainer.args.device}")
print(f"Training examples: {len(dataset['train'])}")
print(f"Validation examples: {len(dataset['validation'])}")

# Train model
trainer.train()

# Evaluate model
results = trainer.evaluate()
print(f"Validation accuracy: {results['eval_accuracy']:.2%}")

# Save model and tokenizer
trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print(f"Training complete! Model saved to {SAVE_PATH}")