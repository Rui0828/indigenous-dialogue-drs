import json
import re
import udicOpenData.dictionary
from udicOpenData.stopwords import rmsw

def tokenize(text: str) -> list[str]:
    """Tokenize using the udicOpenData package."""
    return list(rmsw(text, flag=False))

# def parse_int(text: str) -> int:
#     """Parse the numeric part of the text and convert it to int."""
#     match = re.search(r'\d+', text)
#     return int(match.group()) if match else -1

def parse_int(text): # experiment0310
    """Parse the numeric part of the text and convert it to int. If no number is found, return the original text."""
    # If text is not a string, try to convert it first; if conversion fails, return the original value
    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception as e:
            # Conversion failed; return the original value for easier debugging
            return text

    match = re.search(r'\d+', text)
    if match:
        return int(match.group())
    else:
        return text

def parse_json_response(response: str) -> dict:
    """
    Parse a JSON-formatted response string into a Python dictionary.
    Supports two formats:
    1. Markdown code block: ```json {...} ```
    2. Direct JSON format: {...}
    """
    # First strip whitespace from both ends of the string
    response = response.strip()

    # Try to parse the code block format
    code_block_pattern = r'```(?:json)?\s*(.*?)\s*```'
    code_block_match = re.search(code_block_pattern, response, re.DOTALL)
    if code_block_match:
        json_str = code_block_match.group(1)
    else:
        # Try to parse the direct JSON format
        # Use a non-greedy pattern to match the outermost braces
        raw_json_pattern = r'\{.*?\}'
        raw_json_match = re.search(raw_json_pattern, response, re.DOTALL)
        if raw_json_match:
            json_str = raw_json_match.group(0)
        else:
            raise ValueError("No valid JSON content found, please check whether the response format is correct")

    # Clean up possible extra whitespace and newlines
    json_str = json_str.strip()

    # Fallback handling: remove the trailing comma after the last key-value pair
    json_str = re.sub(r',\s*}', '}', json_str)

    # Try to validate and parse the JSON
    try:
        # First check whether the braces match
        if json_str.count('{') != json_str.count('}'):
            raise ValueError("Invalid JSON format: brace count does not match")

        return json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON, please check whether the response format is correct: {str(e)}\nRaw content: {json_str}")

if __name__ == "__main__":
    # test tokenizer
    # print(tokenize("阿嬤，祝妳生日快樂！"))
    print(tokenize("星爆氣流斬"))
    print(tokenize("Masamaan ko romi’ad anini?"))
    
    # test json parser
    response1 = """
    ```json
    {
        "name": "Alice",
        "age": 30
    }
    ```
    """
    response2 = """
    {
        "name": "Bob",
        "age": 25,
    }
    """
    print(parse_json_response(response1))
