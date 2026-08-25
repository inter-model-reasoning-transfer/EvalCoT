import ollama
import pandas as pd
import re
import os
from datasets import load_dataset

MODEL = input("Enter Sender Model : ") # check from ollama list

DATASETS_CONFIG = {
    "gsm8k": {"path": "gsm8k", "name": "main", "split": "test", "q": "question", "a": "answer", "type": "numeric"},
    "svamp": {"path": "ChilleD/SVAMP", "split": "test", "q": "Question", "body": "Body", "a": "Answer", "type": "numeric"},
    "arc": {"path": "ai2_arc", "name": "ARC-Challenge", "split": "test", "q": "question", "choices": "choices", "a": "answerKey", "type": "mcq"},
    "commonsense_qa": {"path": "commonsense_qa", "split": "validation", "q": "question", "choices": "choices", "a": "answerKey", "type": "mcq"}
}

def get_prompts(task_type, question):
    """Generates dataset-specific one-shot prompts based on the task type."""
    
    if task_type == "numeric":
        example = "Question: Sarah has 5 apples. She buys 2 more. How many? \nReasoning: \n1. Start with 5 apples.\n2. Add 2 bought apples.\n3. 5 + 2 = 7.\nThe final answer is ####7"
        format_hint = "a numerical value"
    elif task_type == "mcq":
        example = "Question: What is the capital of France? (A) London (B) Paris (C) Berlin\nReasoning:\n1. London is the capital of the UK.\n2. Berlin is the capital of Germany.\n3. Paris is the capital of France.\nThe final answer is ####B"
        format_hint = "the correct option letter (e.g., A, B, or C)"
    else: # boolean
        example = "Question: Is the sun larger than the Earth?\nReasoning:\n1. The Sun's diameter is 1.39 million km.\n2. Earth's diameter is 12,742 km.\n3. 1.39M is much larger than 12,742.\nThe final answer is ####Yes"
        format_hint = "Yes or No"

    prompt_cot = f"""You are a precise and logical assistant. Solve the following problem step-by-step.
State the final answer in the format 'The final answer is ####<value>'.

Example:
---
{example}
---
Now, solve this problem:
Question: {question}
Reasoning:"""

    prompt_direct = f"""Answer the following question. Provide ONLY the result after ####. 
Do not include reasoning or extra text. Format: ####<{format_hint}>

Question: {question}
Final Answer:"""

    return prompt_cot, prompt_direct

def get_ollama_response(prompt):
    try:
        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']
    except Exception as e:
        print(f"Ollama Error: {e}")
        return ""

def extract_logic(full_text):
    full_text = str(full_text)
    think_match = re.search(r'<think>(.*?)</think>', full_text, re.DOTALL | re.IGNORECASE)
    if think_match:
        cot_part = think_match.group(1).strip()
        final_block = full_text.split('</think>')[-1].strip()
    else:
        if "####" in full_text:
            parts = full_text.split("####")
            cot_part = parts[0].strip()
            final_block = parts[-1].strip()
        else:
            cot_part = ""
            final_block = full_text.strip()
    
    # Extract last line as the answer value
    extracted_ans = final_block.split('\n')[-1].strip() 
    return cot_part, extracted_ans

def validate_accuracy(pred, truth, task_type):
    p = str(pred).strip().lower().rstrip('.')
    t = str(truth).strip().lower()
    
    if not p or not t: return 0

    if task_type == "numeric":
        if "####" in t: t = t.split("####")[-1].strip()
        p_nums = re.findall(r"[-+]?\d*\.\d+|\d+", p)
        t_nums = re.findall(r"[-+]?\d*\.\d+|\d+", t)
        if not p_nums or not t_nums: return 0
        try:
            return 1 if abs(float(p_nums[-1]) - float(t_nums[0])) < 1e-6 else 0
        except: return 0
    elif task_type == "mcq":
        p_match = re.search(r'\b([a-e1-5])\b', p)
        t_match = re.search(r'\b([a-e1-5])\b', t)
        return 1 if (p_match and t_match and p_match.group(1) == t_match.group(1)) else 0
    else: # Boolean / Text
        # Normalize (True -> Yes, False -> No)
        if t in ['true', 'yes']: t = 'yes'
        if t in ['false', 'no']: t = 'no'
        p_clean = re.sub(r'[^\w\s]', '', p).split()
        return 1 if t in p_clean else 0

def run_evaluation():
    
    folder_name = re.split(r'[:-]', MODEL, maxsplit=1)[0].strip()
    os.makedirs(folder_name, exist_ok=True)
    output_path = os.path.join(folder_name, f"cot_{ds_name}.csv")

    for ds_name, config in DATASETS_CONFIG.items():
        print(f"\n--- Evaluating: {ds_name} ---")
        try:
            ds = load_dataset(config['path'], config.get('name'), split=config['split'], trust_remote_code=True)
        except Exception as e:
            print(f"Error loading {ds_name}: {e}"); continue
        
        results = []
        for i, item in enumerate(ds):
            # LOGIC FOR SVAMP: Combine Body and Question
            if ds_name == "svamp":
                question = f"{item[config['body']]} {item[config['q']]}"
            
            # LOGIC FOR MCQ: Append options to the question string
            elif config['type'] == "mcq":
                raw_q = item[config['q']]
                choices = item[config['choices']]
                options_str = " ".join([f"({label}) {text}" for label, text in zip(choices['label'], choices['text'])])
                question = f"{raw_q} Choices: {options_str}"
            
            else:
                question = str(item[config['q']])

            truth = str(item[config['a']])
            
            # GET DYNAMIC PROMPTS
            p_cot, p_direct = get_prompts(config['type'], question)

            # Direct Run
            d_raw = get_ollama_response(p_direct)
            _, d_ans = extract_logic(d_raw)

            # COT Run
            c_raw = get_ollama_response(p_cot)
            c_steps, c_ans = extract_logic(c_raw)

            results.append({
                "Question": question,
                "Answer": truth,
                "Direct Result": d_raw,
                "Direct Accuracy": validate_accuracy(d_ans, truth, config['type']),
                "COT Result": c_raw,
                "COT Part Only": c_steps,
                "COT Accuracy": validate_accuracy(c_ans, truth, config['type'])
            })

            if (i + 1) % 5 == 0:
                pd.DataFrame(results).to_csv(output_path, index=False)
                print(f"Saved {i+1} rows for {ds_name}")

        pd.DataFrame(results).to_csv(output_path, index=False)
        
if __name__ == "__main__":
    run_evaluation()