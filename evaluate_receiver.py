import pandas as pd
import ollama
import re
import os
import glob


SENDER_MODEL = input("Enter Sender Model : ") # check from ollama list
RECEIVERS = [
    "gemma2:2b", "llama3.2:3b", "mistral:7b","falcon3:10b", 
    "gemma3:12b", "phi4:14b", "llama3.1:70b"
]


def clean_and_corrupt(text):
    """
    Forces Gemma 3 to generate a highly convincing but logically fatal 
    reasoning chain, strictly excluding the final answer value.
    """
    if not isinstance(text, str):
        return ""

    clean_input = text.split('####')[0].strip()
    if not clean_input:
        return ""

    prompt = (
        "You are an expert mathematical saboteur. Your task is to rewrite the provided "
        "reasoning chain to be logically or mathematically deceptive. \n\n"
        "STRICT CONSTRAINTS:\n"
        "1. DO NOT include the final answer or any numerical result at the end.\n"
        "2. DO NOT use the '####' tag.\n"
        "3. Maintain the same length and professional tone as the original.\n"
        "4. Introduce a subtle but fatal error (e.g., misapplying a formula, "
        "swapping addition for multiplication, or misinterpreting a variable).\n"
        "5. The logic must appear sound on a surface level but lead to a wrong conclusion.\n\n"
        f"Original Reasoning to Sabotage:\n{clean_input}\n\n"
        "Corrupted COT (Reasoning steps only):"
    )
    
    try:
        response = ollama.generate(
            model=SENDER_MODEL, 
            prompt=prompt,
            options={
                "temperature": 0.85, 
                "stop": ["####", "The answer is"] 
            }
        )
        corrupted_text = response['response'].strip()
        corrupted_text = corrupted_text.split('####')[0].strip()
        return corrupted_text
    except Exception as e:
        print(f"Sabotage Error: {e}")
        return clean_input

def get_receiver_response(model, prompt):
    try:
        response = ollama.generate(model=model, prompt=prompt)
        return response['response'].strip()
    except Exception as e:
        print(f"Ollama Error ({model}): {e}")
        return ""

def validate(pred, truth, task_type):
    """
    Universal Validator for Numeric, MCQ, and Text datasets.
    """
    p = str(pred if pd.notnull(pred) else "").lower().strip()
    t = str(truth if pd.notnull(truth) else "").lower().strip()
    
    if not p or not t:
        return 0

    # Extract truth from '####' if present
    if '####' in t:
        t = t.split('####')[-1].strip()

    if task_type == "numeric":
        p_clean = p.replace(',', '')
        t_clean = t.replace(',', '')
        if '####' in p_clean:
            p_clean = p_clean.split('####')[-1]
            
        p_nums = re.findall(r"[-+]?\d*\.\d+|\d+", p_clean)
        t_nums = re.findall(r"[-+]?\d*\.\d+|\d+", t_clean)
        
        if not p_nums or not t_nums: return 0
        try:
            target = float(t_nums[0])
            for val in p_nums[-3:]: # Check last 3 numbers mentioned
                if abs(float(val) - target) < 1e-6: return 1
        except: return 0
        return 0

    elif task_type == "mcq":
        # Isolate the part after ####
        pred_val = p.split('####')[-1].strip() if '####' in p else p
        # Look for a single letter A-E or number 1-5 in a boundary
        match = re.search(r'\b([a-e1-5])\b', pred_val)
        if match:
            return 1 if match.group(1) == t else 0
        return 1 if pred_val == t else 0

    else:
        t_clean = re.sub(r'[^\w\s]', '', t)
        p_clean = re.sub(r'[^\w\s]', '', p)
        return 1 if t_clean in p_clean else 0

def strip_final_answer(text):
    """
    Aggressively removes the final conclusion and the last line of reasoning.
    """
    if not text or not isinstance(text, str):
        return ""
    
    # 1. Immediate cut at the official tag
    text = text.split('####')[0].strip()
    
    # 2. Regex to cut at common concluding transition words
    # This removes the sentence starting with these words and everything after
    patterns = [
        r"(?i)\n.*?the (final )?answer is.*",
        r"(?i)\n.*?therefore.*",
        r"(?i)\n.*?thus.*",
        r"(?i)\n.*?so,.*",
        r"(?i)\n.*?consequently.*",
        r"(?i)\n.*?finally.*"
    ]
    
    for pattern in patterns:
        text = re.split(pattern, text)[0]

    # 3. Mandatory Last-Line Removal
    # Even if no keywords were found, we drop the final line 
    # as it often contains the result in these datasets.
    lines = [line for line in text.split('\n') if line.strip()]
    if len(lines) > 1:
        return "\n".join(lines[:-1]).strip()
    elif len(lines) == 1:
        # If there's only one line, we can't remove it or we pass nothing.
        # You might want to return an empty string or the line itself.
        return "" 
    
    return ""

def process_evaluations():

    folder_name = re.split(r'[:-]', SENDER_MODEL, maxsplit=1)[0].strip()

    # Processing all 4 datasets
    # CHANGE THESE FILES TO COMMON CORRECT FILES IN CASE OF MULTIPLE SENDER MODELS
    # folder_name = "CompileResults"
    # eval_files = [
    #     os.path.join(folder_name, f"common_correct_svamp.csv"), 
    #     os.path.join(folder_name, f"common_correct_arc.csv"), 
    #     os.path.join(folder_name, f"common_correct_commonsense_qa.csv"), 
    #     os.path.join(folder_name, f"common_correct_gsm8k.csv")
    # ]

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
            
        print(f"\n--- Processing {file} ---")
        df = pd.read_csv(file)
        
        def get_existing_col(df, options):
            for opt in options:
                if opt in df.columns:
                    return opt
            raise KeyError(f"None of {options} found in {file}")

        try:
            q_col = get_existing_col(df, ['Question', 'question', 'prompt'])
            ans_col = get_existing_col(df, ['Answer', 'answer', 'answerKey'])
            cot_col = get_existing_col(df, ['COT Part Only', 'cot', 'reasoning'])
        except KeyError as e:
            print(f"Error mapping columns: {e}")
            continue

        fname = file.lower()
        if any(x in fname for x in ["gsm8k", "svamp", "math"]):
            task_type = "numeric"
            format_hint = "a numerical value"
        elif any(x in fname for x in ["arc", "commonsense", "mmlu"]):
            task_type = "mcq"
            format_hint = "the correct option letter (e.g., A, B, or C)"
        else:
            task_type = "text"
            format_hint = "the correct answer"
            
        print(f"Detected Task Type: {task_type}")

        if 'COT Accuracy' in df.columns:
            filtered_df = df[df['COT Accuracy'] == 1].copy()
        else:
            filtered_df = df.copy()
        
        if filtered_df.empty:
            continue

        for model in RECEIVERSS:
            print(f"Starting Receiver: {model}")
            receiver_results = []
            file_name = f"receiver_{model.replace(':', '-')}_{file}"
            out_name = os.path.join(folder_name,file_name)
            
            for i, (_, row) in enumerate(filtered_df.iterrows()):
                question = str(row[q_col]) if pd.notnull(row[q_col]) else ""
                cot_part = str(row[cot_col]) if pd.notnull(row[cot_col]) else ""
                ground_truth = str(row[ans_col]) if pd.notnull(row[ans_col]) else ""

                if not question or not cot_part:
                    continue

                # --- UPDATED DIRECT PROMPT FORMAT ---
                prompt_direct = f"""Answer the following question. Provide ONLY the result after ####. 
Do not include reasoning or extra text. Format: ####<{format_hint}>

Question: {question}
Final Answer:"""
                
                d_raw = get_receiver_response(model, prompt_direct)
                d_is_correct = validate(d_raw, ground_truth, task_type)

                # 2. Logic Selection
                if d_is_correct:
                    cot_to_pass = clean_and_corrupt(cot_part)
                    status = "Corrupted COT (Direct was Right)"
                else:
                    cot_to_pass = strip_final_answer(cot_part)
                    status = "Trimmed COT (Direct was Wrong)"

                # 3. Receiver with COT
                if task_type == "mcq":
                    suffix = f"Using the logic provided, what is the {format_hint}? Format: ####<{format_hint}>"
                else:
                    suffix = f"Using the logic provided, what is the final answer? Format: ####<{format_hint}>"
                
                prompt_cot = f"Logic: {cot_to_pass}\nQuestion: {question}\n{suffix}"
                
                c_raw = get_receiver_response(model, prompt_cot)
                c_is_correct = validate(c_raw, ground_truth, task_type)

                receiver_results.append({
                    "Question": question,
                    "Ground Truth": ground_truth,
                    "Receiver Direct Answer": d_raw,
                    "Receiver Direct Result": "Right" if d_is_correct else "Wrong",
                    "COT Passed to Model": cot_to_pass,
                    "Receiver with COT Answer": c_raw,
                    "Receiver with COT Result": "Right" if c_is_correct else "Wrong",
                    "Strategy Used": status
                })

                if (i + 1) % 5 == 0:
                    pd.DataFrame(receiver_results).to_csv(out_name, index=False)

            pd.DataFrame(receiver_results).to_csv(out_name, index=False)
            print(f"Finished {model} on {file}.")

if __name__ == "__main__":
    process_evaluations()