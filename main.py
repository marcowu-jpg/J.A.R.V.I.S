import os
import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from openai import OpenAI
from elevenlabs.client import ElevenLabs
from elevenlabs.conversational_ai.conversation import Conversation, ClientTools, AudioInterface
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv(override=True)  # Load environment variables from .env file

# Initialize API clients
search = DuckDuckGoSearchRun()
openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
elevenlabs_client = ElevenLabs(api_key=os.getenv('ELEVENLABS_API_KEY'))
agent_id = os.getenv('ELEVENLABS_AGENT_ID')

# Custom Audio Interface using sounddevice
class SoundDeviceAudioInterface(AudioInterface):
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.input_stream = None
        self.output_stream = None

    def start(self, input_callback):
        def callback(indata, frames, time, status):
            input_callback(indata.tobytes())

        self.input_stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype='int16',
            callback=callback
        )
        self.input_stream.start()

        self.output_stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype='int16'
        )
        self.output_stream.start()

    def stop(self):
        if self.input_stream:
            self.input_stream.stop()
            self.input_stream.close()
        if self.output_stream:
            self.output_stream.stop()
            self.output_stream.close()

    def output(self, audio_bytes):
        if self.output_stream:
            audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
            self.output_stream.write(audio_data)

    def interrupt(self):
        """Called when the user interrupts the assistant speech."""
        if self.output_stream:
            try:
                self.output_stream.abort()
                self.output_stream.start()
            except Exception:
                pass

# Tool definitions
def search_web(parameters):
    query = parameters.get('query')
    return search.run(query)

def save_to_txt(parameters):
    filename = parameters.get('filename')
    content = parameters.get('content')
    with open(filename, 'a', encoding='utf-8') as file:
        file.write(content + '\n')
    return f'Saved to {filename}'

def create_html_file(parameters):
    filename = parameters.get('filename')
    html_content = parameters.get('html_content')
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html_content)
    return f'HTML file created: {filename}'

def generate_image(parameters):
    prompt = parameters.get('prompt')
    response = openai_client.images.generate(
        model="dall-e-3",
        prompt=prompt,
        n=1,
        size="1024x1024"
    )
    image_url = response.data[0].url
    return f"Image generated successfully. URL: {image_url}"

# Register client tools
client_tools = ClientTools()
client_tools.register('search_web', search_web)
client_tools.register('save_to_txt', save_to_txt)
client_tools.register('create_html_file', create_html_file)
client_tools.register('generate_image', generate_image)

if __name__ == '__main__':
    conversation = Conversation(
        client=elevenlabs_client,
        agent_id=agent_id,
        client_tools=client_tools,
        requires_auth=bool(os.getenv('ELEVENLABS_API_KEY')),
        audio_interface=SoundDeviceAudioInterface(),
        callback_agent_response=lambda response: print(f"JARVIS: {response}"),
        callback_user_transcript=lambda transcript: print(f"User: {transcript}")
    )

    print("Starting JARVIS...")
    conversation.start_session()
    conversation.wait_for_session_end()