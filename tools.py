
import os
import re
import base64
from dotenv import load_dotenv
from openai import OpenAI
from elevenlabs.conversational_ai.conversation import ClientTools
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv()

search = DuckDuckGoSearchRun()
openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))


# TOOL 1 - WEB SEARCH
def search_web(parameters):
    query = parameters.get('query')

    if not query:
        return "Error: No search query provided."

    return search.run(query)


# TOOL 2 - SAVE TEXT FILE
def save_to_txt(parameters):
    filename = parameters.get('filename')
    content = parameters.get('content')

    if not filename or content is None:
        return "Error: Filename or content missing."

    with open(filename, 'a', encoding='utf-8') as file:
        file.write(content + '\n')

    return f'Saved to {filename}'


# TOOL 3 - CREATE HTML WEBSITE
def create_html_file(parameters):
    filename = parameters.get('filename')
    html_content = parameters.get('html_content')

    if not filename or html_content is None:
        return "Error: Filename or HTML content missing."

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return f'HTML file created: {filename}'


# TOOL 4 - GENERATE AND SAVE IMAGE
def generate_image(parameters):
    prompt = parameters.get('prompt')
    filename = parameters.get('filename') or 'generated_image.png'

    if not prompt:
        return "Error: No image prompt provided."

    # Make filename safe
    filename = os.path.basename(filename)
    filename = re.sub(r'[^a-zA-Z0-9_.-]', '_', filename)

    if not filename.lower().endswith('.png'):
        filename += '.png'

    # Generate image using OpenAI
    response = openai_client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size="1024x1024"
    )

    # Convert image data and save it
    image_data = base64.b64decode(response.data[0].b64_json)

    with open(filename, "wb") as file:
        file.write(image_data)

    return f"Image generated successfully and saved as {filename}"


# REGISTER ALL TOOLS WITH ELEVENLABS
client_tools = ClientTools()

client_tools.register('search_web', search_web)
client_tools.register('save_to_txt', save_to_txt)
client_tools.register('create_html_file', create_html_file)
client_tools.register('generate_image', generate_image)
