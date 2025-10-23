import pandas as pd
import json
import re
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
import concurrent.futures
import time
import os

current_dfs = {}
dataset = 'mmedbench'
model = 'o1-mini'
API_CALL_DELAY = 8

def process_response(response_content, language):
    if not response_content.strip():
        return "Rationale not found.", "Error"
    
    rationale = ""
    model_answer = "Error"
    
    answer_patterns = [
        r'(?:答案|Respuesta|Answer)[:：]\s*([A-D])',
        r'(?:选择|Elijo|Choose)\s*([A-D])',
        r'([A-D])(?:\s*is the correct answer|es la respuesta correcta|是正确答案)',
        r'.*?([A-D])\s*$'
    ]
    
    for pattern in answer_patterns:
        match = re.search(pattern, response_content, re.IGNORECASE | re.DOTALL)
        if match:
            model_answer = match.group(1).upper()
            break
    
    if model_answer == "Error":
        all_answers = re.findall(r'[A-D]', response_content)
        if all_answers:
            model_answer = all_answers[-1].upper()
    
    rationale = response_content
    
    return rationale, model_answer

def process_question(question_data, prompt_method, prompt_name, client, language, model_name=model):
    try:
        question = question_data['question']
        options = question_data['options']
        answer_idx = question_data['answer_idx']
        meta_info = question_data['meta_info']
        
        if language == 'spanish':
            instruction = "Proporcione su razonamiento y respuesta en español."
            rationale_label = "Razonamiento"
            answer_label = "Respuesta"
        elif language == 'chinese':
            instruction = "请用中文提供您的推理和答案。"
            rationale_label = "推理"
            answer_label = "答案"
        
        options_text = "\n".join([f"{key}: {value}" for key, value in options.items()])
        
        detailed_prompt = f""" 
        {prompt_method}
        Question: {question}
        Options:
        {options_text}
        
        {instruction}
        CAPITALIZED WORDS are placeholders.
        Fill in the placeholders with your rationale and answer(option).
        The answer must be a single letter (A, B, C, or D).
        
        {rationale_label}: <RATIONALE>
        {answer_label}: <ANSWER>
        """
        
        messages = [{"role": "user", "content": detailed_prompt}]
        
        response = client.chat.completions.create(
            model=model_name,
            messages=messages
        )
        response_content = response.choices[0].message.content
        print(f"LLM Response: {response_content}")  # 디버깅용
        rationale, model_answer = process_response(response_content, language)
        print(f"Parsed - Rationale: {rationale[:100]}...")  # 디버깅용
        print(f"Parsed - Answer: {model_answer}")  # 디버깅용
        
        return {
            'Prompt_Style': prompt_name,
            'Response': response_content,
            'Model_Answer': model_answer,
            'Correct_Answer': answer_idx,
            'Rationale': rationale,
            'LLM': model_name,
            'Question_Type': meta_info,
            'Language': language
        }
        
    except Exception as e:
        print(f"Error in process_question: {str(e)}")
        return {
            'Prompt_Style': prompt_name,
            'Response': "Error",
            'Model_Answer': "Error",
            'Correct_Answer': answer_idx if 'answer_idx' in locals() else "Error",
            'Rationale': f"Error: {str(e)}",
            'LLM': model_name,
            'Question_Type': meta_info if 'meta_info' in locals() else "Error",
            'Language': language
        }

def process_prompt_technique(prompt_data, questions, client, language):
    prompt_name, prompt_method = prompt_data
    print(f"Processing {prompt_name} for {language}...")
    
    try:
        current_df = pd.DataFrame(questions)
        result_columns = [
            'Prompt_Style', 'Response', 'Model_Answer', 'Correct_Answer',
            'Rationale', 'LLM', 'Question_Type', 'Language'
        ]
        
        for col in result_columns:
            current_df[col] = pd.Series(dtype='object')
        
        current_dfs[f"{prompt_name}_{language}"] = current_df
        
        for i in range(len(current_df)):
            print(f"{prompt_name}: Processing question {i+1}/{len(current_df)}")
            result = process_question(current_df.iloc[i], prompt_method, prompt_name, client, language)
            
            for key, value in result.items():
                current_df.at[i, key] = value
                
            current_path = f'./{prompt_name}_{language}_{dataset}_results_{model}.csv'
            current_df.to_csv(current_path, index=False, encoding='utf-8-sig')
            print(f"Waiting {API_CALL_DELAY} seconds before next API call...")
            time.sleep(API_CALL_DELAY)
            
        return prompt_name, current_df
        
    except Exception as e:
        print(f"Error in process_prompt_technique: {str(e)}")
        if 'current_df' in locals() and 'current_path' in locals():
            current_df.to_csv(current_path, index=False, encoding='utf-8-sig')
        return prompt_name, pd.DataFrame()

def load_jsonl(file_path):
    questions = []
    encodings = ['utf-8-sig', 'utf-8', 'latin-1']
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                for line in f:
                    if line.strip():
                        try:
                            question = json.loads(line)
                            if all(k in question for k in ['question', 'options', 'answer_idx', 'meta_info']):
                                questions.append(question)
                        except json.JSONDecodeError as e:
                            print(f"Error decoding line with {encoding}: {e}")
                            continue
                if questions:
                    break
        except UnicodeDecodeError:
            print(f"Failed to decode with {encoding}, trying next encoding...")
            continue
    
    return questions

if __name__ == "__main__":
    _ = load_dotenv(find_dotenv())
    client = OpenAI()
    
    datasets = {
        'spanish': '/Users/sohyeon/Downloads/2024_Research/Open_Medical_Dataset/QAdataset/MMedBench/test/spanish.jsonl',
        'chinese': '/Users/sohyeon/Downloads/2024_Research/Open_Medical_Dataset/QAdataset/MMedBench/test/chinese.jsonl'
    }
    
    prompt_techniques = {
                'Control': None,
                'TradCoT': "Let's solve this medical question step by step.",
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
    
    for dataset_name, file_path in datasets.items():
        try:
            questions = load_jsonl(file_path)
            if not questions:
                print(f"No valid questions loaded from {dataset_name}")
                continue
            
            current_dfs.clear()
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                future_to_prompt = {
                    executor.submit(process_prompt_technique, (name, method), questions, client, dataset_name): name
                    for name, method in prompt_techniques.items()
                }
                
                for future in concurrent.futures.as_completed(future_to_prompt):
                    prompt_name = future_to_prompt[future]
                    try:
                        name, df = future.result()
                        if not df.empty:
                            current_dfs[f"{name}_{dataset_name}"] = df
                    except Exception as e:
                        print(f"Error processing {prompt_name}: {str(e)}")
                
        except Exception as e:
            print(f"Error processing dataset {dataset_name}: {str(e)}")