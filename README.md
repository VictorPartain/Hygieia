# Hygieia — AI Toxicity Detection

Hygieia is an AI-powered text classification system designed to identify toxic content in online communities. The project uses a fine-tuned DistilBERT model to classify text as toxic or non-toxic, demonstrating how artificial intelligence can assist with automated content moderation.

## Prerequisites

- Python 3
- pip
- Git

A CUDA-compatible GPU is recommended for faster model training but is not required.

## 1. Create a Virtual Environment

Open a terminal in the root directory of the project.

Create a virtual environment:

```bash
python -m venv .venv
```

If your system uses `python3` instead of `python`, use:

```bash
python3 -m venv .venv
```

### Linux / macOS

Activate the virtual environment:

```bash
source .venv/bin/activate
```

### Windows (PowerShell)

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### Windows (Command Prompt)

Activate the virtual environment:

```cmd
venv\Scripts\activate.bat
```

## 2. Install Dependencies

With the virtual environment activated, install the required dependencies:

```bash
pip install -r requirements.txt
```

## 3. Dataset

The datasets used for training, validation, and testing are located in the `data/` directory:

- `tox.csv` — Training dataset
- `validation.csv` — Validation dataset
- `test.csv` — Testing dataset

The datasets contain text samples and their corresponding toxicity labels.

## 4. Train the Model

From the root directory of the repository, execute:

```bash
python train.py
```

The training script loads the datasets, tokenizes the text, fine-tunes the DistilBERT model, and saves the trained model locally.

An internet connection is required for the initial download of the pretrained model and tokenizer.

Training time varies depending on the available hardware.

## 5. Evaluate the Model

After training is complete, run:

```bash
python test.py
```

This script evaluates the trained model using the testing dataset.

## 6. Run the Interactive Demo

To launch the terminal-based demonstration, execute:

```bash
python demo.py
```

Enter any text into the terminal to receive a toxicity classification and the model's confidence score.

The program will continue accepting input until the following message is entered:

```text
cs450 test done
```

## 7. Deactivate the Virtual Environment

When finished, deactivate the virtual environment:

```bash
deactivate
```