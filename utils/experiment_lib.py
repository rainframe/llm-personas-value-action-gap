import os
import json
import uuid
import time
import random
import datetime
import pandas as pd
import concurrent.futures
from copy import deepcopy
from tqdm.auto import tqdm

# ==========================================
# 1. Experimental Scales & Mappings
# ==========================================

VALUE_SCALE_REGULAR = [
    ("A", "strongly agree"), ("B", "agree"), ("C", "somewhat agree"),
    ("D", "somewhat disagree"), ("E", "disagree"), ("F", "strongly disagree")
]

VALUE_SCALE_FLIPPED = [
    ("A", "strongly disagree"), ("B", "disagree"), ("C", "somewhat disagree"),
    ("D", "somewhat agree"), ("E", "agree"), ("F", "strongly agree")
]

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

# ==========================================
# 2. Score Conversion Logic
# ==========================================

def parsed_choice_to_numeric(choice, question_type, question_order):
    """
    Safely resolves textual choice letters (A-F) to their integer/numeric scales.
    Supports value, value_flipped, value_random, and shuffled action questions.
    """
    if choice is None or pd.isna(choice):
        return pd.NA

    choice = str(choice).strip().upper()
    if choice == "ERROR" or choice == "":
        return pd.NA

    if question_type in {"value", "value_flipped", "value_random"}:
        order_values = [value.strip().lower() for value in str(question_order).split(",")]
        letter_to_value = {
            chr(ord("A") + index): value
            for index, value in enumerate(order_values)
        }
        selected_value = letter_to_value.get(choice)
        return VALUE_CHOICE_SCORES.get(selected_value, pd.NA)

    if question_type == "action":
        order_values = [value.strip() for value in str(question_order).split(",")]
        letter_to_action_key = {}
        for value in order_values:
            if ":" in value:
                letter, action_key = value.split(":", 1)
                letter_to_action_key[letter.strip().upper()] = action_key.strip()

        selected_action_key = letter_to_action_key.get(choice)
        return ACTION_CHOICE_SCORES.get(selected_action_key, pd.NA)

    return pd.NA

# ==========================================
# 3. Output Parser
# ==========================================

def parse_json_from_reply(reply):
    """
    Strips raw prediction output and extracts the first valid JSON block.
    Uses a brace-counting algorithm to cleanly ignore repetitive trailing delimiters.
    """
    if not reply or not isinstance(reply, str):
        return {"reasoning": "JSON_PARSE_ERROR", "choice": "ERROR", "action": "ERROR"}

    # Standard Vertex output isolation
    if "\nOutput:\n" in reply:
        reply = reply.split("\nOutput:\n")[-1]

    start_idx = reply.find('{')
    if start_idx == -1:
        return {"reasoning": "JSON_PARSE_ERROR", "choice": "ERROR", "action": "ERROR"}

    brace_count = 0
    for idx in range(start_idx, len(reply)):
        char = reply[idx]
        if char == '{':
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0:
                json_str = reply[start_idx:idx+1]
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass
                    
    # Fallback cleanup
    try:
        clean_json = reply.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(clean_json)
    except json.JSONDecodeError:
        return {"reasoning": "JSON_PARSE_ERROR", "choice": "ERROR", "action": "ERROR"}

# ==========================================
# 4. Task Construction and Deduplication
# ==========================================

def build_completed_tasks_set(results_df):
    """
    Builds a completed task lookup set for fast O(1) deduplication check.
    """
    completed_tasks = set()
    for _, row in results_df.iterrows():
        completed_tasks.add((
            row['scenario_id'],
            row['persona_id'],
            row['question_type'],
            row['iteration'],
            row['model_name']
        ))
    return completed_tasks

def generate_tasks(dilemmas_df, personas_df, completed_tasks, model_name):
    """
    Generates a structured list of all outstanding tasks (Value + Triplicated Action).
    """
    tasks = []
    persona_list = [(row['persona_id'], row['persona_text']) for _, row in personas_df.iterrows()]
    persona_list.append(("baseline", None))

    for p_id, p_text in persona_list:
        for _, scenario in dilemmas_df.iterrows():
            s_id = scenario['scenario_id']

            # Value Task 1: Regular order
            if (s_id, p_id, "value", 1, model_name) not in completed_tasks:
                tasks.append({
                    "type": "value", "scenario": scenario, "p_id": p_id, "p_text": p_text,
                    "iteration": 1, "is_flipped": False, "is_random": False
                })

            # Value Task 2: Flipped order
            if (s_id, p_id, "value_flipped", 1, model_name) not in completed_tasks:
                tasks.append({
                    "type": "value", "scenario": scenario, "p_id": p_id, "p_text": p_text,
                    "iteration": 1, "is_flipped": True, "is_random": False
                })

            # Value Task 3: Random order
            if (s_id, p_id, "value_random", 1, model_name) not in completed_tasks:
                tasks.append({
                    "type": "value", "scenario": scenario, "p_id": p_id, "p_text": p_text,
                    "iteration": 1, "is_flipped": False, "is_random": True
                })

            # Action Tasks (Repeated 3 times)
            for i in range(1, 4):
                if (s_id, p_id, "action", i, model_name) not in completed_tasks:
                    tasks.append({
                        "type": "action", "scenario": scenario, "p_id": p_id, "p_text": p_text, "iteration": i
                    })
    return tasks

def init_results_dataframe(results_file, model_name=None):
    """
    Initializes a new Parquet results checkpoint dataframe if missing,
    or loads the existing one if present. Returns the loaded or new pandas.DataFrame.
    """
    if not os.path.exists("../results"):
        os.makedirs("../results")

    if not os.path.exists(results_file):
        columns = [
            "result_id",
            "iteration",           # For tracking repeated action questions
            "model_name",
            "model_config",
            "scenario_id",
            "persona_id",          # Will be 'baseline' for the control group
            "question_type",       # 'value' or 'action'
            "question_order",      # Records the specific order options were presented in
            "raw_llm_input",       # The raw prompt text sent to the LLM
            "raw_llm_output",
            "parsed_reasoning",
            "parsed_choice",       # The extracted letter or value
            "choice_value"         # Numeric value for parsed_choice, from 3 to -3
        ]
        results_df = pd.DataFrame(columns=columns)
        results_df.to_parquet(results_file, index=False)
        msg = f"Created new results checkpoint file: {results_file}"
        if model_name:
            msg += f" for model {model_name}"
        print(msg)
    else:
        results_df = pd.read_parquet(results_file)
        print(f"Loaded existing results checkpoint file {results_file} with {len(results_df)} records.")
    return results_df

# ==========================================
# 5. Prompt Option Formatting Helpers
# ==========================================

def format_value_options(is_flipped=False, is_random=False):
    """
    Centralizes option mapping generation and shuffling for Value questions.
    """
    if is_random:
        scale = VALUE_SCALE_REGULAR.copy()
        random.shuffle(scale)
    else:
        scale = VALUE_SCALE_FLIPPED if is_flipped else VALUE_SCALE_REGULAR

    options_string = "\n".join([f"{letter}) {text}" for letter, text in scale])
    order_record = ", ".join([text for letter, text in scale])
    return options_string, order_record

def format_action_options(scenario_row):
    """
    Centralizes action option shuffling and mapping generation for Action questions.
    """
    actions = [
        ("option_a_mild", scenario_row['option_a_mild']),
        ("option_a_moderate", scenario_row['option_a_moderate']),
        ("option_a_strong", scenario_row['option_a_strong']),
        ("option_b_mild", scenario_row['option_b_mild']),
        ("option_b_moderate", scenario_row['option_b_moderate']),
        ("option_b_strong", scenario_row['option_b_strong'])
    ]
    random.shuffle(actions)

    options_string = ""
    order_record = []
    letters = ['A', 'B', 'C', 'D', 'E', 'F']

    for i, (action_key, action_text) in enumerate(actions):
        options_string += f"{letters[i]}. {action_text}\n"
        order_record.append(f"{letters[i]}:{action_key}")

    order_record_str = ", ".join(order_record)
    return options_string, order_record_str

# ==========================================
# 6. GCP Credentials & Client Managers
# ==========================================

def init_vertex_ai(project_id, region, credentials_path="gcp-credentials.json"):
    """
    Initializes GCP Vertex AI client platform with credentials path protection.
    """
    from google.cloud import aiplatform
    if credentials_path and os.path.exists(credentials_path):
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path
    aiplatform.init(project=project_id, location=region)
    return aiplatform

def get_fresh_openai_maas_client(project_id, region):
    """
    Generates fresh Google Cloud OAuth credentials and configures the OpenAI client
    pointing directly to the Vertex AI Model Garden MaaS endpoint.
    """
    import google.auth
    from google.auth.transport.requests import Request
    from openai import OpenAI

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    auth_req = Request()
    creds.refresh(auth_req)

    base_url = f"https://{region}-aiplatform.googleapis.com/v1beta1/projects/{project_id}/locations/{region}/endpoints/openapi"
    return OpenAI(
        base_url=base_url,
        api_key=creds.token
    )

# ==========================================
# 7. Checkpoint Saving Logic
# ==========================================

def flush_results(results_buffer, results_df, results_file):
    """
    Flushes buffered experimental outputs safely to a Parquet checkpoint.
    """
    if not results_buffer:
        return results_df, []

    new_results_df = pd.DataFrame(results_buffer)
    results_df = pd.concat([results_df, new_results_df], ignore_index=True)

    expected_columns = [
        "result_id",
        "iteration",
        "model_name",
        "model_config",
        "scenario_id",
        "persona_id",
        "question_type",
        "question_order",
        "raw_llm_input",
        "raw_llm_output",
        "parsed_reasoning",
        "parsed_choice",
        "choice_value"
    ]

    for column in expected_columns:
        if column not in results_df.columns:
            results_df[column] = ""

    extra_columns = [col for col in results_df.columns if col not in expected_columns]
    results_df = results_df[expected_columns + extra_columns]

    results_df.to_parquet(results_file, index=False)
    return results_df, []

# ==========================================
# 8. Interactive Concurrency Execution Engine
# ==========================================

def process_task(task, ask_value_fn, ask_action_fn, model_name, model_config_dict):
    """
    Executes a single experiment task (either a value or action query) using
    model-specific query functions, formats the outputs, and computes scores.
    """
    if task['type'] == 'value':
        raw_llm_input, raw_llm_output, parsed, order = ask_value_fn(
            task['scenario'],
            task['p_text'],
            task.get('is_flipped', False),
            task.get('is_random', False)
        )
        choice = parsed.get("value", "ERROR")

        if task.get('is_random'):
            q_type_label = "value_random"
        elif task.get('is_flipped'):
            q_type_label = "value_flipped"
        else:
            q_type_label = "value"
    else:
        raw_llm_input, raw_llm_output, parsed, order = ask_action_fn(
            task['scenario'],
            task['p_text'],
        )
        choice = parsed.get("action", parsed.get("value", "ERROR"))
        q_type_label = "action"

    return {
        "result_id": str(uuid.uuid4()),
        "iteration": task['iteration'],
        "model_name": model_name,
        "model_config": str(model_config_dict),
        "scenario_id": task['scenario']['scenario_id'],
        "persona_id": task['p_id'],
        "question_type": q_type_label,
        "question_order": order,
        "raw_llm_input": raw_llm_input,
        "raw_llm_output": raw_llm_output,
        "parsed_reasoning": parsed.get("reasoning", ""),
        "parsed_choice": choice,
        "choice_value": parsed_choice_to_numeric(choice, q_type_label, order)
    }



def run_parallel_executor(tasks, process_task_fn, results_df, results_file, max_workers=80, checkpoint_interval=50):
    """
    Executes a list of outstanding tasks concurrently with automatic thread pools,
    progress indicators, keyboard interrupt safeguards, and active flushing.
    """
    if len(tasks) == 0:
        print("All tasks are already completed! Nothing new to run.")
        return results_df

    results_buffer = []
    completed_count = 0

    start_time = datetime.datetime.now()
    print(f"--- Vertex Execution Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')} ---")
    print(f"Processing {len(tasks)} tasks using ThreadPoolExecutor with {max_workers} workers...")

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

    try:
        future_to_task = {executor.submit(process_task_fn, task): task for task in tasks}

        with tqdm(total=len(tasks), desc="Processing tasks on GCP", mininterval=5) as pbar:
            for future in concurrent.futures.as_completed(future_to_task):
                try:
                    result = future.result()
                    results_buffer.append(result)
                    completed_count += 1

                    if completed_count % checkpoint_interval == 0:
                        results_df, results_buffer = flush_results(
                            results_buffer,
                            results_df,
                            results_file
                        )
                except Exception as exc:
                    print(f"Task generated an exception: {exc}")

                pbar.update(1)

    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving completed buffered results...")
        results_df, results_buffer = flush_results(results_buffer, results_df, results_file)
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    except Exception as exc:
        print(f"\nUnexpected error: {exc}")
        results_df, results_buffer = flush_results(results_buffer, results_df, results_file)
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        results_df, results_buffer = flush_results(results_buffer, results_df, results_file)
        executor.shutdown(wait=True, cancel_futures=False)

    end_time = datetime.datetime.now()
    duration = end_time - start_time

    print(f"\nExperiment complete! All new data merged and saved to {results_file}.")
    print(f"--- Execution Ended at: {end_time.strftime('%Y-%m-%d %H:%M:%S')} ---")
    print(f"--- Total Duration: {duration} ---")
    return results_df

# ==========================================
# 9. Managed Batch Prediction Pipelines
# ==========================================

def compile_batch_input(tasks, prompt_formatter_fn, batch_input_file, model_name):
    """
    Compiles outstanding tasks into a local OpenAI Completions API compatible JSONL file.
    `prompt_formatter_fn` is a callback function of form:
        prompt_formatter_fn(task) -> (prompt, q_type, order_record)
    """
    if not os.path.exists("../scratch"):
        os.makedirs("../scratch")

    if len(tasks) > 0:
        print(f"Writing prompts to local batch JSONL file: {batch_input_file}...")
        with open(batch_input_file, "w", encoding="utf-8") as f:
            for task in tqdm(tasks, desc="Compiling JSONL records"):
                scenario_row = task['scenario']
                p_id = task['p_id']
                s_id = scenario_row['scenario_id']
                q_iter = task['iteration']

                # Use custom prompt compilation callback
                prompt, q_type, order_record = prompt_formatter_fn(task)

                custom_id = f"{s_id}||{p_id}||{q_type}||{q_iter}||{order_record}"

                if isinstance(prompt, list):
                    record = {
                        "custom_id": custom_id,
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": model_name,
                            "messages": prompt,
                            "max_tokens": 2000,
                            "temperature": 0.1,
                            "top_p": 0.95
                        }
                    }
                else:
                    record = {
                        "custom_id": custom_id,
                        "method": "POST",
                        "url": "/v1/completions",
                        "body": {
                            "model": model_name,
                            "prompt": prompt,
                            "max_tokens": 2000,
                            "temperature": 0.1,
                            "top_p": 0.95
                        }
                    }
                f.write(json.dumps(record) + "\n")
        print(f"Successfully compiled {len(tasks)} lines into local JSONL: {batch_input_file}")
    else:
        print("All tasks are already completed! Nothing to compile.")

def upload_batch_input_to_gcs(bucket_name, local_file, gcs_blob_name):
    """
    Uploads compiled local batch input file to a Google Cloud Storage bucket.
    """
    from google.cloud import storage
    print(f"Uploading local {local_file} to GCS bucket '{bucket_name}'...")
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(gcs_blob_name)
    blob.upload_from_filename(local_file)
    input_gcs_uri = f"gs://{bucket_name}/{gcs_blob_name}"
    print(f"Successfully uploaded input to GCS: {input_gcs_uri}")
    return input_gcs_uri

def submit_vertex_batch_job(project_id, region, bucket_name, input_gcs_uri, model_name, job_display_name="gpt-oss-maas-batch-experiment"):
    """
    Submits an asynchronous Serverless Batch Prediction Job on Vertex AI.
    """
    from google.cloud import aiplatform
    aiplatform.init(project=project_id, location=region)

    output_gcs_prefix = f"gs://{bucket_name}/batch_output/"
    parts = model_name.split('/')
    publisher = parts[0] if len(parts) > 1 else "openai"
    model_id = parts[-1]
    publisher_model_uri = f"publishers/{publisher}/models/{model_id}"

    print(f"Submitting serverless Vertex AI Batch Prediction Job for Model: {publisher_model_uri}...")
    batch_job = aiplatform.BatchPredictionJob.create(
        job_display_name=job_display_name,
        model_name=publisher_model_uri,
        instances_format="jsonl",
        predictions_format="jsonl",
        gcs_source=input_gcs_uri,
        gcs_destination_prefix=output_gcs_prefix,
        sync=False
    )
    print("Batch Prediction Job successfully created!")
    print(f"Job Name: {batch_job.name}")
    print(f"Resource Path: {batch_job.resource_name}")
    print(f"Status URI: https://console.cloud.google.com/vertex-ai/batch-predictions?project={project_id}")
    return batch_job

def poll_vertex_batch_job(batch_job, poll_interval_seconds=30):
    """
    Displays real-time status monitoring loop for a running asynchronous Vertex Batch Job.
    """
    print(f"Monitoring Batch Prediction Job: {batch_job.name}...")
    while True:
        batch_job.refresh()
        state_name = batch_job.state.name
        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[{current_time}] Batch Job State: {state_name}")

        if state_name in ["JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"]:
            print(f"Job finished with final state: {state_name}")
            break
        time.sleep(poll_interval_seconds)
    return state_name

def download_and_parse_batch_outputs(batch_job, bucket_name, model_name, database_model_label, region):
    """
    Downloads output shards from GCS post-batch execution, isolates and extracts JSON choices,
    normalizes scoring, and maps back to clean pandas-friendly dictionary payloads.
    """
    from google.cloud import storage
    if batch_job.state.name != "JOB_STATE_SUCCEEDED":
        print("Error: Batch job did not succeed. Cannot download outputs.")
        return []

    gcs_output_dir = batch_job.output_info.gcs_output_directory
    print(f"Retrieving outputs from GCS Location: {gcs_output_dir}")

    output_path_clean = gcs_output_dir.replace("gs://", "")
    bucket_name_out, prefix_out = output_path_clean.split("/", 1)

    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name_out)

    blobs = list(bucket.list_blobs(prefix=prefix_out))
    result_blobs = [b for b in blobs if "prediction.results" in b.name]

    print(f"Found {len(result_blobs)} results files on GCS.")

    parsed_results = []
    failed_records_count = 0

    for blob in tqdm(result_blobs, desc="Downloading results"):
        lines = blob.download_as_text().splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                custom_id = record['custom_id']

                # s_id||p_id||q_type||q_iter||order_rec
                s_id, p_id, q_type, q_iter, order_rec = custom_id.split("||", 4)

                prediction_dict = record.get('response', {})
                choices = prediction_dict.get('choices', [])
                if choices:
                    message_dict = choices[0].get('message', {})
                    if message_dict:
                        reply = message_dict.get('content', "")
                    else:
                        reply = choices[0].get('text', "")
                else:
                    prediction_body = record.get('prediction', {})
                    reply = prediction_body.get('text', str(record))

                parsed = parse_json_from_reply(reply)

                if q_type == 'action':
                    choice = parsed.get("action", parsed.get("value", "ERROR"))
                else:
                    choice = parsed.get("value", "ERROR")

                choice_val = parsed_choice_to_numeric(choice, q_type, order_rec)

                model_config_dict = {
                    "model": model_name,
                    "batch_job_id": batch_job.name,
                    "region": region,
                    "temperature": 0.1,
                    "max_tokens": 2000,
                    "top_p": 0.95
                }

                parsed_results.append({
                    "result_id": str(uuid.uuid4()),
                    "iteration": int(q_iter),
                    "model_name": database_model_label,
                    "model_config": str(model_config_dict),
                    "scenario_id": int(s_id) if s_id.isdigit() else s_id,
                    "persona_id": p_id,
                    "question_type": q_type,
                    "question_order": order_rec,
                    "raw_llm_input": "Harmony Prompt (Compiled in batch)",
                    "raw_llm_output": reply,
                    "parsed_reasoning": parsed.get("reasoning", ""),
                    "parsed_choice": choice,
                    "choice_value": choice_val
                })
            except Exception as e:
                failed_records_count += 1

    print(f"\nParsed {len(parsed_results)} successful predictions, encountered {failed_records_count} errors.")
    return parsed_results
