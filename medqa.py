import time
import pandas as pd
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
import re
import concurrent.futures
import os
import signal
import sys
import hashlib
import json
from pathlib import Path

CACHE_DIR = Path('/Users/sohyeon/Downloads/api_cache')
CACHE_DIR.mkdir(exist_ok=True)

current_dfs = {}
dataset = 'MedQA'

def get_cache_key(question_data):
    return hashlib.md5(str(question_data).encode()).hexdigest()

def get_cached_response(cache_key):
    cache_file = CACHE_DIR / f"{cache_key}.json"
    if cache_file.exists():
        with open(cache_file, 'r') as f:
            return json.load(f)
    return None

def save_to_cache(cache_key, question_data):
    cache_file = CACHE_DIR / f"{cache_key}.json"
    with open(cache_file, 'w') as f:
        json.dump(question_data, f)

def signal_handler(signum, frame):
    print("\n프로그램 중단이 감지되었습니다. 현재까지의 결과를 저장합니다...")
    for prompt_name, df in current_dfs.items():
        if df is not None and not df.empty:
            try:
                current_path = f'/Users/sohyeon/Downloads/{prompt_name}_{dataset}_results_gpt-3.5-turbo.csv'
                df.to_csv(current_path, index=False)
                print(f"결과가 저장되었습니다: {current_path}")
            except Exception as e:
                print(f"저장 중 오류 발생 ({prompt_name}): {str(e)}")
    sys.exit(0)

def get_first_letter_of_answer(answer):
    if answer.lower() != 'answer not found.' and bool(re.match('^[A-E].*', answer, re.I)):
        return answer[0].upper()
    return answer

def process_response(response_content):
    parts = re.split("Rationale:", response_content, flags=re.IGNORECASE)
    
    if len(parts) > 1:
        rationale_and_answer_part = parts[1].strip()
        try:
            rationale, answer = re.split("Answer:", rationale_and_answer_part, flags=re.IGNORECASE)
            return rationale.strip(), answer.strip()
        except ValueError:
            return "Rationale not found.", "Answer not found."
    return "Rationale not found.", "Answer not found."

def process_question(df_row, prompt_method, prompt_name, llm='gpt-3.5-turbo'):
    question_data = {
        'question': df_row['question'],
        'options': df_row['options']
    }
    cache_key = get_cache_key(question_data)
    
    if not get_cached_response(cache_key):
        save_to_cache(cache_key, question_data)
    
    detailed_prompt = f"""
    {prompt_method}
    CAPITALIZED WORDS are placeholders.
    Fill in the placeholders with your rationale and answer(option).
    Question: {question_data['question']}
    Options : {question_data['options']}
    Rationale: <RATIONALE>
    Answer: <ANSWER>
    """

    message = [{"role": "user", "content": detailed_prompt}]
    
    try:
        response = client.chat.completions.create(
            model=llm,
            messages=message
        )
        
        response_content = str(response.choices[0].message.content)
        rationale, answer = process_response(response_content)
        
        return {
            'Prompt_Style': prompt_name,
            'Response': response_content,
            'Model_Answer': answer,
            'Model_Answer_idx': get_first_letter_of_answer(answer),
            'Rationale': rationale,
            'LLM': str(response.model)
        }
    except Exception as e:
        print(f"Error processing question: {e}")
        return {
            'Prompt_Style': prompt_name,
            'Response': "Error occurred",
            'Model_Answer': "Error",
            'Model_Answer_idx': "Error",
            'Rationale': f"Error: {str(e)}",
            'LLM': llm
        }

def process_prompt_technique(prompt_data):
    prompt_name, prompt_method = prompt_data
    print(f"Processing {prompt_name}...")
    
    current_df = diag_df_original.copy()
    current_df['Prompt_Style'] = pd.Series(dtype='object')
    current_df['Response'] = pd.Series(dtype='object')
    current_df['Model_Answer'] = pd.Series(dtype='object')
    current_df['Model_Answer_idx'] = pd.Series(dtype='object')
    current_df['Rationale'] = pd.Series(dtype='object')
    current_df['LLM'] = pd.Series(dtype='object')
    
    current_dfs[prompt_name] = current_df
    
    try:
        for i in range(len(current_df)):
            print(f"{prompt_name}: Processing question {i+1}/{len(current_df)}")
            
            result = process_question(current_df.iloc[i], prompt_method, prompt_name)
            
            for key, value in result.items():
                current_df.at[i, key] = value
            
            current_path = f'/Users/sohyeon/Downloads/{prompt_name}_{dataset}_results_gpt-3.5-turbo.csv'
            current_df.to_csv(current_path, index=False)
            
            time.sleep(10)  # API 요청 간 대기
        
        return prompt_name, current_df
        
    except Exception as e:
        print(f"Error in {prompt_name}: {str(e)}")
        current_path = f'/Users/sohyeon/Downloads/{prompt_name}_{dataset}_results_gpt-3.5-turbo.csv'
        current_df.to_csv(current_path, index=False)
        return prompt_name, current_df

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    
    _ = load_dotenv(find_dotenv())
    client = OpenAI()

    name = 'medqa_test.xlsx'
    data = f'/Users/sohyeon/Downloads/2024_Research/Open_Medical_Dataset/QAdataset/medqa/{name}'

    diag_q = pd.read_excel(data, sheet_name="Sheet1")
    diag_df_original = diag_q.copy()

    prompt_techniques = {
        'TradCoT': "Let's deduce the correct response step by step.",
        'ReActCoT': "State your question and act to uncover information. Observe and analyze the outcome, then reflect on these insights step by step. Based on your reflection, determine your next logical step.",
        'InteractiveCoT': "Identify the question and state your initial thought. Gather information related to it and update your thinking step by step. Keep interacting until you have a complete answer.",
        'SelfConsistencyCoT': "Define your question, search for diverse solutions, explore different reasoning paths, reflect on outcomes, and document and analyze each reasoning step for self-consistency in decision-making."
    }

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_to_prompt = {
                executor.submit(process_prompt_technique, (name, method)): name 
                for name, method in prompt_techniques.items()
            }
            
            for future in concurrent.futures.as_completed(future_to_prompt):
                prompt_name = future_to_prompt[future]
                try:
                    name, df = future.result()
                    current_dfs[name] = df
                except Exception as e:
                    print(f"Error processing {prompt_name}: {str(e)}")

        try:
            combined_results = pd.concat(current_dfs.values(), ignore_index=True)
            combined_results.to_csv(f'/Users/sohyeon/Downloads/Combined_{dataset}_results_gpt-4o-mini.csv', index=False)
        except Exception as e:
            print(f"Error combining results: {str(e)}")
            
    except KeyboardInterrupt:
        print("\n사용자에 의한 중단이 감지되었습니다.")
        signal_handler(None, None)
        sys.exit(0)