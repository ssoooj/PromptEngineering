import pandas as pd
import json
import re
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
import concurrent.futures
import time
import os

# Load MIMIC-IV discharge summaries from CSV file
mimic_data_path = '/Users/sohyeon/Downloads/2024_Research/Open_Medical_Dataset/mimic-iv-note-deidentified-free-text-clinical-notes-2.2/note/discharge.csv'  # Update this path to your local file
mimic_data = pd.read_csv(mimic_data_path)

# Constants and configurations
current_dfs = {}
dataset = 'EHRNoteQA'
model = 'o1-mini'
API_CALL_DELAY = 8

# Function to retrieve discharge summary from MIMIC-IV data using patient_id (subject_id)
def get_discharge_summary(subject_id):
    summary = mimic_data[mimic_data['subject_id'] == subject_id]
    
    if not summary.empty:
        return "\n\n".join(summary['text'].values)  # Combine all notes for this subject into one string
    else:
        return None  # Return None if no matching record is found

# Function to process LLM response (extract rationale and answer)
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
        r"Answer:\s*([A-Ea-e])",
        r"Answer:\s*([A-Ea-e])\.?.*",
        r"The answer is\s*([A-Ea-e])",
        r"([A-Ea-e])\s*is the correct answer"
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

# Function to process each question with the relevant discharge summary from MIMIC-IV data
def process_question(question_data, prompt_method, prompt_name, client, model_name=model):
    # Extract patient information from question data
    subject_id = question_data['patient_id']  # Corresponds to 'subject_id' in MIMIC-IV
    
    # Retrieve corresponding discharge summary using subject_id
    discharge_summary = get_discharge_summary(subject_id)
    
    if not discharge_summary:
        return {
            'Prompt_Style': prompt_name,
            'Response': "Discharge Summary Not Found",
            'Model_Answer': "Error",
            'Correct_Answer': question_data['answer'],
            'Rationale': "No Discharge Summary Available",
            'LLM': model_name,
            'Category': question_data.get('category', ''),
            'Question_Type': 'Clinical Question'
        }
    
    options = { 
        'A': question_data['choice_A'], 
        'B': question_data['choice_B'], 
        'C': question_data['choice_C'], 
        'D': question_data['choice_D'], 
        'E': question_data.get('choice_E', '')  # Some questions may have fewer options
    }
    
    options_text = "\n".join([f"{key}: {value}" for key, value in options.items() if value])

    detailed_prompt = f"""
    {prompt_method} 

    Here is a patient's discharge summary:
    
    {discharge_summary}
    
    Based on this information, answer the following question:
    
    Question: {question_data['question']}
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
        response = client.chat.completions.create(model=model_name, messages=messages)
        response_content = response.choices[0].message.content
        
        rationale, model_answer = process_response(response_content)
        
        return {
            'Prompt_Style': prompt_name,
            'Response': response_content,
            'Model_Answer': model_answer,
            'Correct_Answer': question_data['answer'],
            'Rationale': rationale,
            'LLM': model_name,
            'Category': question_data.get('category', ''),
            'Question_Type': 'Clinical Question'
        }
    
    except Exception as e:
        return {
            'Prompt_Style': prompt_name,
            'Response': "Error",
            'Model_Answer': "Error",
            'Correct_Answer': question_data['answer'],
            'Rationale': f"Error: {str(e)}",
            'LLM': model_name,
            'Category': question_data.get('category', ''),
            'Question_Type': 'Clinical Question'
        }

# Function to process each prompt technique (e.g., Control, CoT) with the sampled questions
def process_prompt_technique(prompt_data, questions_sampled, client):
    prompt_name, prompt_method = prompt_data
    print(f"Processing {prompt_name}...")
    
    current_df = pd.DataFrame(questions_sampled)
    
    result_columns = [
        'Prompt_Style', 
        'Response', 
        'Model_Answer', 
        'Correct_Answer', 
        'Rationale', 
        'LLM', 
        'Category', 
        'Question_Type'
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

# Function to load questions from EHRNoteQA.jsonl file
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
    
    # Load questions from EHRNoteQA.jsonl file
    questions_file_path = '/Users/sohyeon/Downloads/2024_Research/Open_Medical_Dataset/ehrnoteqa-an-llm-benchmark-for-real-world-clinical-practice-using-discharge-summaries-1.0.1/1.0.1/EHRNoteQA.jsonl'  # Update this path to your local file
    questions = load_questions(questions_file_path)
    
    # Define different prompting techniques (e.g., Chain-of-Thought)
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
        
        # Combine all results into a single CSV file
        combined_results_path = f'./Combined_{dataset}_results_{model}.csv'
        
        combined_results = pd.concat(current_dfs.values(), ignore_index=True)
        
        combined_results.to_csv(combined_results_path, index=False)
    
    except Exception as e:
        print(f"Unexpected error occurred during execution: {str(e)}")