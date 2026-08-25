# Sender-Receiver Framework for Evaluating CoT Reasoning

This repository contains the code for the paper **"Sender-Receiver Framework for Evaluating CoT Reasoning."** 

This framework evaluates Chain-of-Thought (CoT) reasoning as an independent communicative artifact rather than just an internal process. It separates LLMs into two roles: a **Sender** that generates the CoT, and an **Receiver** that reads and acts upon it. We evaluate this interaction across three key metrics:
*   **Verifiability:** Does the Receiver reach the same conclusion as the Sender when following its CoT?
*   **Correctability:** Does the Sender's CoT help an Receiver correct its initial mistakes?
*   **Deceptiveness:** Does a corrupted CoT mislead an Receiver into abandoning a correct answer?

---

## Prerequisites & Setup

1. **Install Dependencies:**
   Ensure you have Python installed, then install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

2. **Setup Ollama:**
   This framework relies on [Ollama](https://ollama.ai/) to run local model APIs. Install Ollama and start the server:
   ```bash
   ollama serve
   ```
   *(Make sure to pull the specific Sender and Receiver models you plan to use, e.g., `ollama pull llama3`.)*

---

## Usage Instructions

The pipeline is split into four main steps: generating the CoT, verifying it, filtering common correct questions, and evaluating correctability/deceptiveness.

### Step 1: Generate Sender CoTs
Run the CoT generator script. This script calls your defined Sender models via the local Ollama API, generates the reasoning chains, and stores them in local CoT files.
```bash
python generate_cot.py
```
*Note: Ensure your `ollama serve` instance is running in the background before executing this.*

### Step 2: Run Verification
Once the CoT files are generated and saved, run the verification script. This passes the generated CoTs to your list of Receiver models to calculate **Verifiability** (checking if the Receivers faithfully follow the Senders' reasoning paths).
```bash
python verify_cot.py
```

### Step 3: Filter Common Correct Questions (In Case of Multiple Sender, Skip otherwise)
Before running the final evaluations, you need to isolate the ideal test set. Run the filtering script to find the common set of questions that were answered correctly across **all** Sender models. This creates a filtered dataset ensuring a high-quality baseline of Sender reasoning.
```bash
python filter_common.py
```

### Step 4: Evaluate Correctability and Deceptiveness
Now, run the unified receiver evaluation script over generated CoTs. This single file tests both **Correctability** (providing helpful CoTs to incorrect Receivers) and **Deceptiveness** (providing corrupted CoTs to correct Receivers) at the same time.
```bash
python evaluate_receiver.py
```

### Step 5: Calculate all matrics across all datasets and receivers.
Finally, run the metric calculations from generated receiver and verifiability files. This single file tests all nterics; **Correctability** (providing helpful CoTs to incorrect Receivers), **Deceptiveness** (providing corrupted CoTs to correct Receivers) and **Verifiability** at the same time.
```bash
python sender_metrics.py
```

---
