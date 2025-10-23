import pandas as pd
import json
import re
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
import concurrent.futures
import time
import os

# Constants and configurations
current_dfs = {}
dataset = 'GPQA'
model = 'o1-mini'
API_CALL_DELAY = 8

def process_response(response_content):
    if not response_content.strip():
        return "Rationale not found.", "Error"
    
    rationale = ""
    model_answer = "Error"
    
    rationale_patterns = [
        r"Rationale:\s*(.*?)(?=Answer:|$)",
        r"Reasoning:\s*(.*?)(?=Answer:|$)",
        r"Explanation:\s*(.*?)(?=Answer:|$)"
    ]
    
    answer_patterns = [
        r"Answer:\s*([A-Da-d])",
        r"Answer:\s*([A-Da-d])\.?.*",
        r"The answer is\s*([A-Da-d])",
        r"([A-Da-d])\s*is the correct answer"
    ]
    
    for pattern in rationale_patterns:
        match = re.search(pattern, response_content, re.IGNORECASE | re.DOTALL)
        if match:
            rationale = match.group(1).strip()
            break
            
    for pattern in answer_patterns:
        match = re.search(pattern, response_content, re.IGNORECASE)
        if match:
            model_answer = match.group(1).upper()
            break
            
    if not rationale:
        rationale = "Rationale not found."
        
    return rationale, model_answer

def process_question(question_data, prompt_method, prompt_name, client, model_name=model):
    # GPQA 데이터셋의 구조에 맞게 옵션 구성
    options = {
        'A': question_data['Correct Answer'],
        'B': question_data['Incorrect Answer 1'],
        'C': question_data['Incorrect Answer 2'],
        'D': question_data['Incorrect Answer 3']
    }
    
    options_text = "\n".join([f"{key}: {value}" for key, value in options.items() if value])
    
    detailed_prompt = f""" 
    {prompt_method}
    Question: {question_data['Question']}
    Options: {options_text}
    
    CAPITALIZED WORDS are placeholders.
    Fill in the placeholders with your rationale and answer(option).
    The answer must be a single letter (A, B, C, D, or E).
    Do not add any letter to your answer other than a single capital.
    
    Rationale: <RATIONALE>
    Answer: <ANSWER>
    """
    
    messages = [{"role": "user", "content": detailed_prompt}]
    
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages
        )
        response_content = response.choices[0].message.content
        rationale, model_answer = process_response(response_content)
        
        return {
            'Prompt_Style': prompt_name,
            'Response': response_content,
            'Model_Answer': model_answer,
            'Correct_Answer': 'A',
            'Rationale': rationale,
            'LLM': model_name,
            'Domain': question_data['High-level domain'],
            'Subdomain': question_data['Subdomain'],
            'Difficulty': question_data["Writer's Difficulty Estimate"],
            'Expert_Validator_Accuracy': question_data['Expert Validator Accuracy'],
            'Non_Expert_Validator_Accuracy': question_data['Non-Expert Validator Accuracy']
        }
        
    except Exception as e:
        return {
            'Prompt_Style': prompt_name,
            'Response': "Error",
            'Model_Answer': "Error",
            'Correct_Answer': 'A',
            'Rationale': f"Error: {str(e)}",
            'LLM': model_name,
            'Domain': question_data['High-level domain'],
            'Subdomain': question_data['Subdomain'],
            'Difficulty': question_data["Writer's Difficulty Estimate"],
            'Expert_Validator_Accuracy': question_data['Expert Validator Accuracy'],
            'Non_Expert_Validator_Accuracy': question_data['Non-Expert Validator Accuracy']
        }

def process_prompt_technique(prompt_data, questions_sampled, client):
    prompt_name, prompt_method = prompt_data
    print(f"Processing {prompt_name}...")
    
    current_df = pd.DataFrame(questions_sampled)
    result_columns = [
        'Prompt_Style', 'Response', 'Model_Answer', 'Correct_Answer',
        'Rationale', 'LLM', 'Domain', 'Subdomain', 'Difficulty',
        'Expert_Validator_Accuracy', 'Non_Expert_Validator_Accuracy'
    ]
    
    for col in result_columns:
        current_df[col] = pd.Series(dtype='object')
    
    current_dfs[prompt_name] = current_df
    
    try:
        for i in range(len(current_df)):
            print(f"{prompt_name}: Processing question {i+1}/{len(current_df)}")
            result = process_question(current_df.iloc[i], prompt_method, prompt_name, client)
            
            for key, value in result.items():
                current_df.at[i, key] = value
                
            current_path = f'./{prompt_name}_{dataset}_results_{model}.csv'
            current_df.to_csv(current_path, index=False)
            print(f"Waiting {API_CALL_DELAY} seconds before next API call...")
            time.sleep(API_CALL_DELAY)
            
        return prompt_name, current_df
        
    except Exception as e:
        print(f"Error in {prompt_name}: {str(e)}")
        current_path = f'./{prompt_name}_{dataset}_results_{model}.csv'
        current_df.to_csv(current_path, index=False)
        return prompt_name, current_df

if __name__ == "__main__":
    _ = load_dotenv(find_dotenv())
    client = OpenAI()
    
    gpqa_file_path = '/Users/sohyeon/Downloads/2024_Research/Open_Medical_Dataset/QAdataset/gpqa/gpqa_main.csv'
    questions = pd.read_csv(gpqa_file_path)
    
    prompt_techniques = {
        'Control': None,
        'TradCoT': "Let's deduce the correct response step by step.",
        'ReActCoT': ("State your question and act to uncover information. "
                     "Observe and analyze the outcome; reflect on these insights step by step. "
                     "Based on your reflection determine your next logical step."),
        'SelfConsistencyCoT': ("Define your question; search for diverse solutions; "
                               "explore different reasoning paths; reflect on outcomes; "
                               "document and analyze each reasoning step for self-consistency."),
        'InteractiveCoT': ("Identify the question and state your initial thought. "
                           "Gather information related to it and update your thinking step by step. "
                           "Keep interacting until you have a complete answer.")
    }
    
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            future_to_prompt = {
                executor.submit(process_prompt_technique, (name, method), questions, client): name
                for name, method in prompt_techniques.items()
            }
            
            for future in concurrent.futures.as_completed(future_to_prompt):
                prompt_name = future_to_prompt[future]
                try:
                    name, df = future.result()
                    current_dfs[name] = df
                except Exception as e:
                    print(f"Error processing {prompt_name}: {str(e)}")
                    
        combined_results_path = f'./Combined_{dataset}_results_{model}.csv'
        combined_results = pd.concat(current_dfs.values(), ignore_index=True)
        combined_results.to_csv(combined_results_path, index=False)
        
    except Exception as e:
        print(f"Unexpected error occurred during execution: {str(e)}")