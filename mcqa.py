import random
import pandas as pd
import numpy as np
import json
import re
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
import concurrent.futures
import time

current_dfs = {}
dataset = 'MEDMCQA'
API_CALL_DELAY = 10

def process_response(response_content):
    if not response_content.strip():
        return "Rationale not found.", "Answer not found."

    parts = re.split("Rationale:", response_content, flags=re.IGNORECASE)
    if len(parts) > 1:
        rationale_and_answer_part = parts[1].strip()
        try:
            rationale, answer = re.split("Answer:", rationale_and_answer_part, flags=re.IGNORECASE)
            return rationale.strip(), answer.strip()
        except ValueError:
            return "Rationale not found.", "Answer not found."
    return "Rationale not found.", "Answer not found."

def get_first_letter_of_answer(answer):
    answer = answer.strip().upper()
    if answer.startswith("A"):
        return "1"
    elif answer.startswith("B"):
        return "2"
    elif answer.startswith("C"):
        return "3"
    elif answer.startswith("D"):
        return "4"
    else:
        return "Error"

def map_cop_to_answer(cop_value):
    mapping = {1: 'A', 2: 'B', 3: 'C', 4: 'D'}
    return mapping.get(cop_value)

def process_question(question_data, prompt_method, prompt_name, llm='gpt-4o-mini'):
    options = {
        'A': question_data['opa'],
        'B': question_data['opb'],
        'C': question_data['opc'],
        'D': question_data['opd']
    }
    
    options_text = "\n".join([f"{key}: {value}" for key, value in options.items()])
    
    detailed_prompt = f"""
    {prompt_method}
    CAPITALIZED WORDS are placeholders. 
    Fill in the placeholders with your rationale and answer(option).
    Question: {question_data['question']}
    Options: {options_text}
    Subject: {question_data['subject_name']}
    Question Type: {question_data['choice_type']}
    Rationale: <RATIONALE>
    Answer: <ANSWER>
    """

    message = [{"role": "user", "content": detailed_prompt}]
    
    for retry in range(3):
        try:
            print(f"Making API call (attempt {retry + 1}/3)...")
            response = client.chat.completions.create(
                model=llm,
                messages=message
            )
            response_content = str(response.choices[0].message.content)
            print(f"Raw response content: {response_content}")
            
            rationale, answer = process_response(response_content)
            model_answer_idx = get_first_letter_of_answer(answer)
            
            correct_answer_letter = map_cop_to_answer(question_data.get('cop', -1))
            
            result = {
                'Prompt_Style': prompt_name,
                'Response': response_content,
                'Model_Answer': answer,
                'Model_Answer_idx': model_answer_idx,
                'Correct_Answer': correct_answer_letter,
                'Rationale': rationale,
                'LLM': str(response.model),
                'Subject': question_data['subject_name'],
                'Question_Type': question_data['choice_type']
            }
            
            return result
        
        except Exception as e:
            print(f"Error on attempt {retry + 1}: {str(e)}")
            
            if retry < 2:
                print(f"Waiting before retrying...")
                time.sleep(API_CALL_DELAY)
            else:
                return {
                    'Prompt_Style': prompt_name,
                    'Response': "Error after all retries",
                    'Model_Answer': "Error",
                    'Model_Answer_idx': "Error",
                    'Correct_Answer': map_cop_to_answer(question_data.get('cop', -1)),
                    'Rationale': f"Error after 3 attempts: {str(e)}",
                    'LLM': llm,
                    'Subject': question_data['subject_name'],
                    'Question_Type': question_data['choice_type']
                }


def process_prompt_technique(prompt_data, questions_sampled):
    prompt_name, prompt_method = prompt_data
    print(f"Processing {prompt_name}...")
    
    current_df = pd.DataFrame(questions_sampled)
    
    result_columns = ['Prompt_Style', 'Response', 'Model_Answer', 'Model_Answer_idx', 
                      'Correct_Answer', 'Rationale', 'LLM', 'Subject', 'Question_Type']
    
    for col in result_columns:
        current_df[col] = pd.Series(dtype='object')
    
    current_dfs[prompt_name] = current_df
    
    try:
        for i in range(len(current_df)):
            print(f"{prompt_name}: Processing question {i+1}/{len(current_df)}")
            result = process_question(current_df.iloc[i], prompt_method, prompt_name)
            
            for key, value in result.items():
                current_df.at[i, key] = value
            
            current_path = f'./{prompt_name}_{dataset}_results_gpt-4o-mini.csv'
            current_df.to_csv(current_path, index=False)
            
            print(f"Waiting {API_CALL_DELAY} seconds before next API call...")
            time.sleep(API_CALL_DELAY)
        
        return prompt_name, current_df
    
    except Exception as e:
        print(f"Error in {prompt_name}: {str(e)}")
        
        current_path = f'./{prompt_name}_{dataset}_results_gpt-4o-mini.csv'
        current_df.to_csv(current_path, index=False)
        
        return prompt_name, current_df


def load_questions(file_path):
    questions = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, start=1):
            try:
                questions.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON on line {line_number}: {e}")
    
    return questions

if __name__ == "__main__":
    _ = load_dotenv(find_dotenv())
    
    client = OpenAI()
    
    questions = load_questions('/Users/sohyeon/Downloads/2024_Research/Open_Medical_Dataset/QAdataset/medmcqa/dev.json')
    
    random.seed(42)
    questions_sampled = random.sample(questions, min(1000, len(questions)))
    
    prompt_techniques = {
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
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_prompt = {
                executor.submit(process_prompt_technique, (name, method), questions_sampled): name 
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
            combined_results.to_csv(f'./Combined_{dataset}_results_gpt-4o-mini.csv', index=False)
        
        except Exception as e:
            print(f"Error combining results: {str(e)}")
    
    except Exception as e:
        print(f"Unexpected error occurred during execution: {str(e)}")
