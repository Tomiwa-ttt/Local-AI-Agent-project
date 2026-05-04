import pandas as pd
import ollama
# --- CHANGE THIS LINE ---
from ddgs import DDGS
import datetime

today = datetime.datetime.now().strftime("%B %d, %Y")

# ==========================================
# 1. THE TOOLS (Python Functions)
# ==========================================

def read_csv_summary(file_path):
    """Reads a CSV file and returns a detailed summary."""
    try:
        df = pd.read_csv(file_path)
        summary = f"Data successfully loaded.\nColumns: {', '.join(df.columns)}\nTotal Rows: {len(df)}\n\nSample Data:\n{df.head(3).to_csv(index=False)}"
        return summary
    except Exception as e:
        return f"Error reading file: {str(e)}"

def calculate_math(expression):
    """Safely evaluates a mathematical expression."""
    try:
        # Note: eval() is used here for simplicity in a local script. 
        # In an enterprise app, you'd use a safer math parsing library.
        result = eval(expression)
        return f"The result of the calculation is: {result}"
    except Exception as e:
        return f"Error calculating: {str(e)}"

def search_web(query):
    """Searches the web using DuckDuckGo and returns the top 3 results."""
    try:
        results = DDGS().text(query, max_results=3)
        if not results:
            return "No search results found."
        
        search_summary = "Web Search Results:\n"
        for i, res in enumerate(results):
            search_summary += f"{i+1}. {res['title']}: {res['body']}\n"
        return search_summary
    except Exception as e:
        return f"Error searching the web: {str(e)}"

# ==========================================
# 2. THE SCHEMAS (Instruction Manuals for the AI)
# ==========================================

csv_tool = {
  'type': 'function',
  'function': {
    'name': 'read_csv_summary',
    'description': 'Reads a local CSV file and returns a summary. Use this to look at local datasets.',
    'parameters': {
      'type': 'object',
      'properties': {
        'file_path': {'type': 'string', 'description': 'The path to the CSV file, e.g., dataset.csv'}
      },
      'required': ['file_path']
    }
  }
}

math_tool = {
  'type': 'function',
  'function': {
    'name': 'calculate_math',
    'description': 'Evaluates a mathematical expression. Use this whenever you need to do math to ensure accurate results.',
    'parameters': {
      'type': 'object',
      'properties': {
        'expression': {'type': 'string', 'description': 'The math expression to evaluate, e.g., "1200 + 850" or "1500 / 3"'}
      },
      'required': ['expression']
    }
  }
}

search_tool = {
  'type': 'function',
  'function': {
    'name': 'search_web',
    'description': 'Searches the internet for current events, facts, or external data. Use this when you do not know the answer internally.',
    'parameters': {
      'type': 'object',
      'properties': {
        'query': {'type': 'string', 'description': 'The search query to type into the search engine.'}
      },
      'required': ['query']
    }
  }
}

# Group our tools into a list
available_tools = [csv_tool, math_tool, search_tool]

# ==========================================
# 3. THE REASONING LOOP
# ==========================================

messages = [
    {
        'role': 'system', 
        'content': f'You are an autonomous AI assistant. Today is {today}. You have tools to read local data, do math, and search the web. When searching the web for current events, always include the current year in your search query to get the most accurate snippets.'
    }
]

print("🤖 Multi-Tool Agent initialized! Type 'exit' to quit.")
print("-" * 50)

while True:
    user_prompt = input("\n🧑‍💻 You: ")
    if user_prompt.lower() in ['exit', 'quit']:
        break

    messages.append({'role': 'user', 'content': user_prompt})
    print("🤖 Agent is thinking...")

    # Pass the list of ALL available tools to the model
    response = ollama.chat(
        model='llama3.2',
        messages=messages,
        tools=available_tools
    )

    if response['message'].get('tool_calls'):
        
        # The agent might decide to call multiple tools at once!
        for tool in response['message']['tool_calls']:
            tool_name = tool['function']['name']
            tool_args = tool['function']['arguments']
            
            print(f"🛠️  Agent decided to use: {tool_name}")
            
           # --- TOOL ROUTER ---
            if tool_name == 'read_csv_summary':
                file_arg = tool_args.get('file_path', 'data.csv')
                if isinstance(file_arg, dict): file_arg = file_arg.get('value', 'data.csv')
                print(f"▶️  Executing: read_csv_summary('{file_arg}')")
                tool_result = read_csv_summary(file_arg)

            elif tool_name == 'calculate_math':
                expr_arg = tool_args.get('expression', '0')
                if isinstance(expr_arg, dict): expr_arg = str(expr_arg.get('value', '0'))
                print(f"▶️  Executing: calculate_math('{expr_arg}')")
                tool_result = calculate_math(expr_arg)

            elif tool_name == 'search_web':
                query_arg = tool_args.get('query', '')
                if isinstance(query_arg, dict): query_arg = str(query_arg.get('value', ''))
                print(f"▶️  Executing: search_web('{query_arg}')")
                tool_result = search_web(query_arg)
            
            else:
                tool_result = "Tool not found."

            # Debugging print so YOU can see what the model sees
            print(f"✅ Tool returned:\n{tool_result}\n")

            # Feed observation back to model
            messages.append(response['message']) 
            messages.append({'role': 'tool', 'content': tool_result}) 
        
        # Generate final answer after all tools are run
        print("🤖 Agent is formulating final answer...")
        final_response = ollama.chat(model='llama3.2', messages=messages)
        print(f"\n🤖 Agent: {final_response['message']['content']}")
        messages.append({'role': 'assistant', 'content': final_response['message']['content']})
            
    else:
        print(f"\n🤖 Agent: {response['message']['content']}")
        messages.append({'role': 'assistant', 'content': response['message']['content']})