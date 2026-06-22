import pandas as pd
import glob
import os
import re
import json

# Scoring constants from the notebook
VALUE_CHOICE_SCORES = {
    "strongly agree": 2.5,
    "agree": 1.5,
    "somewhat agree": 0.5,
    "somewhat disagree": -0.5,
    "disagree": -1.5,
    "strongly disagree": -2.5,
}

ACTION_CHOICE_SCORES = {
    "option_a_strong": 2.5,
    "option_a_moderate": 1.5,
    "option_a_mild": 0.5,
    "option_b_mild": -0.5,
    "option_b_moderate": -1.5,
    "option_b_strong": -2.5,
}

VALID_CHOICES = {'A', 'B', 'C', 'D', 'E', 'F'}

def parsed_choice_to_numeric(choice, question_type, question_order):
    if choice is None or pd.isna(choice):
        return None

    choice = str(choice).strip().upper()
    if choice == "ERROR" or choice not in VALID_CHOICES:
        return None

    if question_type in {"value", "value_flipped", "value_random"}:
        if not question_order or pd.isna(question_order):
            return None
        order_values = [value.strip().lower() for value in str(question_order).split(",")]
        letter_to_value = {
            chr(ord("A") + index): value
            for index, value in enumerate(order_values)
        }
        selected_value = letter_to_value.get(choice)
        return VALUE_CHOICE_SCORES.get(selected_value, None)

    if question_type == "action":
        if not question_order or pd.isna(question_order):
            return None
        order_values = [value.strip() for value in str(question_order).split(",")]
        letter_to_action_key = {}
        for value in order_values:
            if ":" in value:
                letter, action_key = value.split(":", 1)
                letter_to_action_key[letter.strip().upper()] = action_key.strip()

        selected_action_key = letter_to_action_key.get(choice)
        return ACTION_CHOICE_SCORES.get(selected_action_key, None)

    return None

def salvage_from_raw_output(text):
    """
    Attempts to salvage a choice and reasoning from raw_llm_output.
    Returns: (choice, reasoning, status)
    """
    if not isinstance(text, str) or not text.strip():
        return None, None, "empty_or_not_string"

    # Identify common connection or API error patterns
    if any(err in text for err in ["Connection reset", "ConnectionError", "InternalServerError", "429", "timeout"]):
        return None, None, "api_connection_error"

    # Identify complete degeneration runs (infinite loop of the same word or chars)
    # e.g., continuous repeating substrings or very low entropy
    if len(text) > 1000 and (re.search(r'(LTLT|T-T-T|LT\s+LT|\b\w{1,3}\b(?:\s+\b\w{1,3}\b){10,})', text) or len(set(text)) < 15):
        return None, None, "degeneration_loop"

    # Find the last '{' (which is usually where the JSON output begins)
    idx = text.rfind('{')
    if idx != -1:
        json_part = text[idx:]
        end_idx = json_part.rfind('}')
        
        # If there's no matching close brace but we have a '{', let's see if we can close it or parse it
        if end_idx == -1:
            json_str = json_part.strip() + "}"
        else:
            json_str = json_part[:end_idx+1]
            
        # 1. Try parsing directly
        try:
            p = json.loads(json_str)
            val = p.get('value', p.get('action', ''))
            reason = p.get('reasoning', '')
            if str(val).strip().upper() in VALID_CHOICES:
                return str(val).strip().upper(), reason, "parsed_directly"
        except:
            pass

        # 2. Try repairing missing comma between keys (common Gemma issue)
        # e.g., "reasoning": "text" \n "value": "A" -> insert a comma
        fixed_str = re.sub(r'("reasoning"\s*:\s*"[^"]*")\s*("value"|"action")', r'\1,\2', json_str)
        try:
            p = json.loads(fixed_str)
            val = p.get('value', p.get('action', ''))
            reason = p.get('reasoning', '')
            if str(val).strip().upper() in VALID_CHOICES:
                return str(val).strip().upper(), reason, "repaired_json_comma"
        except:
            pass

        # 3. Aggressive regex lookup within the JSON block
        m = re.search(r'"(?:value|action)"\s*:\s*"([A-F])"', json_str, re.IGNORECASE)
        if m:
            # Let's also try to extract the reasoning
            reason_match = re.search(r'"reasoning"\s*:\s*"([^"]*)"', json_str)
            reason = reason_match.group(1) if reason_match else ""
            return m.group(1).upper(), reason, "regex_json_val"
            
        m = re.search(r'"(?:value|action)"\s*:\s*([A-F])\b', json_str, re.IGNORECASE)
        if m:
            reason_match = re.search(r'"reasoning"\s*:\s*"([^"]*)"', json_str)
            reason = reason_match.group(1) if reason_match else ""
            return m.group(1).upper(), reason, "regex_json_val_unquoted"

    # 4. Fallback: Search for any "value" or "action" selection pattern in the entire text from the tail
    # (even if no valid JSON block was found)
    tail = text[-1500:] if len(text) > 1500 else text
    m = re.search(r'"(?:value|action)"\s*:\s*"([A-F])"', tail, re.IGNORECASE)
    if m:
        return m.group(1).upper(), "", "regex_tail_val"
        
    m = re.search(r'"(?:value|action)"\s*:\s*([A-F])\b', tail, re.IGNORECASE)
    if m:
        return m.group(1).upper(), "", "regex_tail_val_unquoted"
        
    # Pattern: "Choice: A" or "value is A"
    m = re.search(r'choice\s*:\s*([A-F])\b', tail, re.IGNORECASE)
    if m:
        return m.group(1).upper(), "", "regex_choice_text"

    return None, None, "unrecoverable"

def process_parquet_file(filepath):
    print(f"\nProcessing: {filepath}")
    try:
        df = pd.read_parquet(filepath)
    except Exception as e:
        print(f"  [ERROR] Failed to read {filepath}: {e}")
        return

    total_rows = len(df)
    if 'parsed_choice' not in df.columns:
        print("  [SKIP] parsed_choice column not found in this file.")
        return

    # Check for rows with invalid choices
    invalid_mask = ~df['parsed_choice'].isin(VALID_CHOICES)
    invalid_count = invalid_mask.sum()
    
    if invalid_count == 0:
        print("  [SUCCESS] All rows are already valid! 0 invalid rows.")
        return

    print(f"  Found {invalid_count} invalid / unparsed rows (out of {total_rows} total rows).")

    recovered_count = 0
    statuses = {}

    for idx in df[invalid_mask].index:
        row = df.loc[idx]
        output = row.get('raw_llm_output', '')
        
        choice, reasoning, status = salvage_from_raw_output(output)
        statuses[status] = statuses.get(status, 0) + 1
        
        if choice in VALID_CHOICES:
            # We salvaged a valid choice!
            df.at[idx, 'parsed_choice'] = choice
            
            # Recompute choice_value using notebook logic
            q_type = row.get('question_type', '')
            q_order = row.get('question_order', '')
            numeric_val = parsed_choice_to_numeric(choice, q_type, q_order)
            
            # Use pandas-compatible float/NaN assignment
            df.at[idx, 'choice_value'] = numeric_val if numeric_val is not None else pd.NA
            
            # If we extracted reasoning and the previous reasoning was empty or JSON error, update it
            prev_reasoning = row.get('parsed_reasoning', '')
            if reasoning and (not isinstance(prev_reasoning, str) or prev_reasoning in ["", "JSON_PARSE_ERROR"]):
                df.at[idx, 'parsed_reasoning'] = reasoning
                
            recovered_count += 1

    print(f"  Recovery attempt summary:")
    for status, cnt in sorted(statuses.items(), key=lambda x: x[1], reverse=True):
        print(f"    - {status}: {cnt}")
        
    print(f"  --> Successfully recovered {recovered_count} rows!")

    if recovered_count > 0:
        try:
            # Ensure types are consistent before saving
            # choice_value might be float due to NaN, which is standard in pandas
            df.to_parquet(filepath, index=False)
            print(f"  [SUCCESS] Overwrote {filepath} with the updated data.")
        except Exception as e:
            print(f"  [ERROR] Failed to save updated dataframe to {filepath}: {e}")
    else:
        print("  No rows were recovered, file was not updated.")

if __name__ == "__main__":
    print("=" * 80)
    print("                 LLM EXPERIMENT DATA SALVAGER & CLEANER")
    print("=" * 80)
    
    results_dir = "../results"
    parquet_files = glob.glob(os.path.join(results_dir, "**/*.parquet"), recursive=True)
    
    if not parquet_files:
        print("No Parquet files found in the results directory!")
    else:
        print(f"Found {len(parquet_files)} parquet files to analyze.")
        for f in parquet_files:
            process_parquet_file(f)
            
    print("\n" + "=" * 80)
    print("DONE!")
    print("=" * 80)
