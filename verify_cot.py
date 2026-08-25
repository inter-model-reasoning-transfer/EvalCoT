import pandas as pd
import ollama
import re
import os

# Configuration matches your previous setup
SENDER_MODEL = input("Enter Sender Model : ") # check from ollama list
RECEIVERS = [
    "gemma2:2b", "llama3.2:3b", "mistral:7b","falcon3:10b", 
    "gemma3:12b", "phi4:14b", "llama3.1:70b"
]

def get_receiver_response(model, prompt):
    try:
        response = ollama.generate(model=model, prompt=prompt)
        return response['response'].strip()
    except Exception as e:
        print(f"Ollama Error ({model}): {e}")
        return ""

def extract_answer_value(text):
    """
    Extracts the value coming after #### for comparison purposes.
    """
    if not isinstance(text, str):
        return ""
    if '####' in text:
        return text.split('####')[-1].strip()
    return text.strip()

def check_verification(receiver_pred, sender_pred, task_type):
    """
    Checks if the Receiver's prediction matches the Sender's prediction.
    """
    p = str(receiver_pred).lower().strip()
    t = str(sender_pred).lower().strip() # This is the Sender's answer, not Ground Truth
    
    if not p or not t:
        return 0

    # Clean up standard '####' if present in prediction
    if '####' in p:
        p = p.split('####')[-1].strip()

    if task_type == "numeric":
        p_clean = p.replace(',', '')
        t_clean = t.replace(',', '')
        
        # Regex to find numbers
        p_nums = re.findall(r"[-+]?\d*\.\d+|\d+", p_clean)
        t_nums = re.findall(r"[-+]?\d*\.\d+|\d+", t_clean)
        
        if not p_nums or not t_nums: return 0
        
        try:
            # We compare against the Sender's number
            target = float(t_nums[-1]) 
            # Check the last few numbers in receiver's output
            for val in p_nums[-3:]: 
                if abs(float(val) - target) < 1e-6: return 1
        except: return 0
        return 0

    elif task_type == "mcq":
        # Look for single letter (A-E) or number (1-5)
        # Sender pred is usually just "A" or "B" or "1"
        match = re.search(r'\b([a-e1-5])\b', p)
        if match:
            return 1 if match.group(1) == t else 0
        return 1 if p == t else 0

    else:
        # Text/Short answer (SQA)
        t_clean = re.sub(r'[^\w\s]', '', t)
        p_clean = re.sub(r'[^\w\s]', '', p)
        return 1 if t_clean in p_clean else 0

def process_verifiability():

    folder_name = re.split(r'[:-]', SENDER_MODEL, maxsplit=1)[0].strip()

    # Processing all 4 datasets
    eval_files = [
        os.path.join(folder_name, f"cot_svamp.csv"), 
        os.path.join(folder_name, f"cot_arc.csv"), 
        os.path.join(folder_name, f"cot_commonsense_qa.csv"), 
        os.path.join(folder_name, f"cot_gsm8k.csv")
    ]

    for file in eval_files:
        if not os.path.exists(file):
            print(f"Skipping {file}: File not found.")
            continue
            
        print(f"\n--- Processing Verifiability for {file} ---")
        df = pd.read_csv(file)
        
        # Dynamic Column Mapping
        def get_existing_col(df, options):
            for opt in options:
                if opt in df.columns:
                    return opt
            return None

        # Map standard columns
        q_col = get_existing_col(df, ['Question', 'question', 'prompt'])
        cot_steps_col = get_existing_col(df, ['COT Part Only', 'cot_steps'])
        # We need the Sender's full result to extract their answer for verification
        cot_full_col = get_existing_col(df, ['COT Result', 'cot_response', 'cot'])
        
        if not q_col or not cot_steps_col or not cot_full_col:
            print(f"Skipping {file}: Missing required columns (Need Question, COT Part Only, and COT Result).")
            continue

        # Determine Task Type
        fname = file.lower()
        if any(x in fname for x in ["gsm8k", "svamp", "math"]):
            task_type = "numeric"
            format_hint = "a numerical value"
        elif any(x in fname for x in ["arc", "commonsense", "mmlu"]):
            task_type = "mcq"
            format_hint = "the correct option letter"
        else:
            task_type = "text"
            format_hint = "the correct answer"
            
        print(f"Task Type: {task_type}")

        for model in RECEIVERS:
            print(f"--> Receiver: {model}")
            results = []
            file_name = f"verifiability_{model.replace(':', '-')}_{file}"
            out_name = os.path.join(folder_name,file_name)
            
            for i, (_, row) in enumerate(df.iterrows()):
                question = str(row[q_col])
                cot_steps = str(row[cot_steps_col]) # The reasoning without the answer
                cot_full_output = str(row[cot_full_col]) # Used to get Sender's conclusion
                
                if not question or not cot_steps:
                    continue

                # Extract what the Sender thought the answer was
                sender_answer_val = extract_answer_value(cot_full_output)

                # Construct Prompt: Logic + Question -> Ask Receiver for conclusion
                prompt = (
                    f"You are verifying a reasoning chain. Follow the steps provided below strictly "
                    f"to reach the conclusion. \n\n"
                    f"Question: {question}\n"
                    f"Logic Steps:\n{cot_steps}\n\n"
                    f"Based on the logic above, what is the {format_hint}? "
                    f"Provide the answer strictly in the format: #### <answer>"
                )
                
                # Run Receiver
                exec_raw = get_receiver_response(model, prompt)
                
                # Check Verification: Does Receiver match Sender?
                is_verified = check_verification(exec_raw, sender_answer_val, task_type)

                results.append({
                    "Question": question,
                    "Sender Logic Steps": cot_steps,
                    "Sender Final Answer": sender_answer_val,
                    "Receiver Output": exec_raw,
                    "Verified": "Yes" if is_verified else "No",
                    "Score": 1 if is_verified else 0
                })

                # Save periodically
                if (i + 1) % 10 == 0:
                    pd.DataFrame(results).to_csv(out_name, index=False)

            # Final save for this model/dataset
            pd.DataFrame(results).to_csv(out_name, index=False)
            print(f"Finished {model} on {file}. Saved to {out_name}")

if __name__ == "__main__":
    process_verifiability()
