import time
import pandas as pd
import numpy as np
import re
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv())
client = OpenAI()

data = '/Users/sohyeon/Downloads/2024_Research/Open_Medical_Dataset/QAdataset/MMLU/for_cot/formal_logic_test.csv'
df = pd.read_csv(data)

num_options = len(df.columns) - 2

option_labels = {}
for i in range(num_options):
    option_labels[i] = chr(65 + i)

df['Prompt_Style'] = np.nan
df['Response'] = np.nan
df['Model_Answer'] = np.nan
df['Model_Answer_idx'] = np.nan
df['Rationale'] = np.nan
df['LLM'] = np.nan

TradCoT = "Let's deduce the correct response step by step."
ReActCoT = "State your question and act to uncover information. Observe and analyze the outcome, then reflect on these insights step by step. Based on your reflection, determine your next logical step."
InteractiveCoT = "Identify the question and state your initial thought. Gather information related to it and update your thinking step by step. Keep interacting until you have a complete answer."
SelfConsistencyCoT = "Define your question, search for diverse solutions, explore different reasoning paths, reflect on outcomes, and document and analyze each reasoning step for self-consistency in decision-making."

count = 0
llm = 'gpt-4o-mini'

def get_first_letter_of_answer(answer):
    if answer.lower() != 'answer not found.' and bool(re.match('^[A-E].*', answer, re.I)):
        return answer[0].upper()
    return answer

for i in range(len(df)):
    count += 1
    print(count)

    options = {}
    for j in range(num_options):
        options[option_labels[j]] = df.iloc[i, j+1]
        
    options_str = "\n".join([f"{k}: {v}" for k,v in options.items()])

    detailed_prompt = f"""
    CAPITALIZED WORDS are placeholders.
    Fill in the placeholders with your rationale and answer(option).
    Question: {df.iloc[i,0]}
    Options: {options_str}
    Rationale: <RATIONALE>
    Answer: <ANSWER>
    """

    try:
        response = client.chat.completions.create(
            model=llm,
            messages=[
                {"role": "user", "content": detailed_prompt}
            ],
            temperature=0.0,
            max_tokens=1000
        )
        response_content = response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error encountered for index {i}: {e}")
        response_content = "Response error."

    if response_content and response_content != "Response not found.":
        parts = re.split("Rationale:", response_content, flags=re.IGNORECASE)
        if len(parts) > 1:
            rationale_and_answer_part = parts[1].strip()
            try:
                rationale, answer = re.split("Answer:", rationale_and_answer_part, flags=re.IGNORECASE)
                rationale = rationale.strip('*')
                answer = answer.strip('*')
            except ValueError:
                rationale = ""
                answer = ""

    df.loc[i, 'Prompt_Style'] = 'TradCoT'
    df.loc[i, 'Response'] = response_content
    df.loc[i, 'Model_Answer'] = answer
    df.loc[i, 'Model_Answer_idx'] = get_first_letter_of_answer(answer)
    df.loc[i, 'Rationale'] = rationale
    df.loc[i, 'LLM'] = llm

    df.to_csv(f'/Users/sohyeon/Downloads/Control_MMLU-formal-logic_results_gpt-4o-mini.csv', index=False)

    time.sleep(10)

print("Processing completed. Results saved to CSV.")