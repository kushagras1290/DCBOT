import os
import discord
from discord.ext import commands
import requests
import json
from dotenv import load_dotenv
from io import BytesIO
import google.generativeai as genai

load_dotenv()

DISCORD_BOT_TOKEN = os.getenv('DISCORD_TOKEN')
HF_API_TOKEN = os.getenv('HUGGINGFACE_API_TOKEN')
GOOGLE_API_KEY = os.getenv('GEMINI_API_KEY')

HF_MUSIC_API_URL = "https://api-inference.huggingface.co/models/facebook/musicgen-stereo-small"
HF_IMAGE_API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-xl-base-1.0"

hf_headers = {
    "Authorization": f"Bearer {HF_API_TOKEN}",
    "Content-Type": "application/json"
}

intents = discord.Intents.default()
intents.typing = True
intents.message_content = True

bot = commands.Bot(command_prefix='.', intents=intents)

genai.configure(api_key=GOOGLE_API_KEY)

conversation_histories = {}

model = genai.GenerativeModel("gemini-1.5-flash")

def call_gemini_api(prompt, context="You are a helpful assistant."):
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(f"{context} {prompt}")
    
    if hasattr(response, 'text'):
        return response.text
    else:
        return "Error: Could not fetch a valid response from the Gemini API."

def chat_with_gemini(user_id, user_input):
    if user_id not in conversation_histories:
        conversation_histories[user_id] = []
    
    conversation = conversation_histories[user_id]
    conversation.append({"author": "user", "content": user_input})
    
    # Constructing the full conversation as context isn't necessary with generative models
    prompt = "\n".join([f"{msg['author']}: {msg['content']}" for msg in conversation])
    
    try:
        response = model.generate_content(prompt)
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        return "I'm sorry, I couldn't generate a response."
    
    if hasattr(response, 'text'):
        assistant_reply = response.text
        conversation.append({"author": "assistant", "content": assistant_reply})
        return assistant_reply
    else:
        return "I'm sorry, I couldn't generate a response."


def generate_music(prompt):
    data = json.dumps({"inputs": prompt})
    response = requests.post(HF_MUSIC_API_URL, headers=hf_headers, data=data)
    
    if response.status_code == 200:
        mp3_filename = "generated_music.mp3"
        with open(mp3_filename, 'wb') as f:
            f.write(response.content)
        return mp3_filename
    else:
        raise Exception(f"Failed to generate music: {response.text}")

def generate_image(prompt):
    payload = {
        "inputs": prompt,
        "parameters": {
            "num_inference_steps": 28,
            "guidance_scale": 7.0,
        }
    }
    response = requests.post(HF_IMAGE_API_URL, headers=hf_headers, json=payload)
    
    if response.status_code == 200:
        return BytesIO(response.content)
    else:
        raise Exception(f"Failed to generate image: {response.text}")

@bot.event
async def on_ready():
    print(f'{bot.user} has connected to Discord!')

@bot.command(name='chat')
async def chat_command(ctx, *, message: str):
    user_id = str(ctx.author.id)
    response = chat_with_gemini(user_id, message)
    await ctx.send(response)

@bot.command(name='music')
async def music_command(ctx, *, prompt: str):
    await ctx.send(f"Generating music for: {prompt}...")
    try:
        mp3_filename = generate_music(prompt)
        await ctx.send(file=discord.File(mp3_filename))
    except Exception as e:
        await ctx.send(f"Failed to generate music: {str(e)}")

@bot.command(name='ask')
async def ask_command(ctx, *, question: str):
    print(f"Processing .ask command: {question}")
    response = call_gemini_api(question)
    await ctx.send(response)

@bot.command(name='image')
async def image_command(ctx, *, prompt: str):
    await ctx.send("Generating image, please wait...")
    try:
        image_data = generate_image(prompt)
        await ctx.send(file=discord.File(image_data, 'generated_image.png'))
    except Exception as e:
        await ctx.send(f"Failed to generate an image: {str(e)}")

@bot.command(name='code')
async def code_command(ctx, *, prompt: str):
    print(f"Processing .code command: {prompt}")
    response = call_gemini_api(prompt, context="You are a helpful programming assistant. Provide code snippets and explanations.")
    await ctx.send(f"```\n{response}\n```")

@bot.command(name='math')
async def math_command(ctx, *, problem: str):
    print(f"Processing .math command: {problem}")
    response = call_gemini_api(problem, context="You are a helpful math assistant. Solve math problems and show your work.")
    await ctx.send(response)

@bot.event
async def on_message(message):
    if message.author == bot.user:
        return
    await bot.process_commands(message)

bot.run(DISCORD_BOT_TOKEN)
