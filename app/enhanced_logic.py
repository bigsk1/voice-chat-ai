import os
import asyncio
import json
import re
import time
from datetime import datetime
from pathlib import Path
from fastapi import APIRouter
from .shared import clients, conversation_history, get_current_character, is_client_active, set_client_inactive
from .app_logic import (
    save_conversation_history,
    open_file,
    render_prompt_template,
    analyze_mood,
    sanitize_response,
    apply_tts_filter,
    characters_folder,
    load_character_specific_history,
    save_character_specific_history,
    PINK,
    RESET_COLOR,
    NEON_GREEN,
    MAX_CHAR_LENGTH
)
from .story_time import (
    add_message_timestamp,
    augment_story_system_message,
    enforce_story_response_headers,
    history_for_model,
)
from .transcription import transcribe_audio
from .chat_models import (
    DEFAULT_OPENAI_MODEL,
    OPENAI_CHAT_MODELS,
    OPENAI_CHAT_URL,
    normalize_openai_model,
)
from .openai_compat import build_openai_chat_payload
from .openai_tts import (
    DEFAULT_TTS_MODEL,
    SpeechError,
    normalize_hosted_speed,
    normalize_hosted_voice,
    synthesize_speech,
)

router = APIRouter()

# Serialize transitions so an old task cannot reset the next conversation.
_conversation_lock = asyncio.Lock()
enhanced_conversation_active = False
enhanced_conversation_task = None
enhanced_speed = normalize_hosted_speed(os.getenv("VOICE_SPEED"))
enhanced_voice = normalize_hosted_voice(os.getenv("OPENAI_TTS_VOICE"))
enhanced_model = normalize_openai_model(os.getenv("OPENAI_MODEL"), hosted=True)
# Enhanced always talks to OpenAI, even when the dashboard uses a local model.
if enhanced_model not in OPENAI_CHAT_MODELS:
    enhanced_model = DEFAULT_OPENAI_MODEL
enhanced_tts_model = DEFAULT_TTS_MODEL
ENHANCED_AUDIO_PATH = Path(__file__).resolve().parents[1] / "outputs" / "output_enhanced.wav"
enhanced_transcription_model = os.getenv("OPENAI_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe")
enhanced_audio_stop_requested = False
enhanced_audio_pause_requested = False
enhanced_audio_playing = False

# Debug flags to control verbose output
DEBUG_AUDIO_LEVELS = False  # Set to True to see audio level output in the console
DEBUG = os.getenv("DEBUG", "false").lower() == "true"  # Control detailed debug output

# Quit phrases that will stop the conversation when detected
QUIT_PHRASES = ["quit", "exit"]

def enhanced_settings():
    return {
        "character": get_current_character(),
        "voice": normalize_hosted_voice(enhanced_voice),
        "model": enhanced_model,
        "tts_model": DEFAULT_TTS_MODEL,
        "transcription_model": enhanced_transcription_model,
    }


def enhanced_session_state():
    """Restore an existing conversation without starting another speech request."""
    playing = enhanced_conversation_active and enhanced_audio_playing
    return {
        "active": enhanced_conversation_active,
        "playing": playing,
        "paused": playing and enhanced_audio_pause_requested,
        "settings": enhanced_settings(),
    }


def request_enhanced_audio_stop():
    global enhanced_audio_stop_requested, enhanced_audio_pause_requested
    enhanced_audio_stop_requested = True
    enhanced_audio_pause_requested = False

def reset_enhanced_audio_controls():
    global enhanced_audio_stop_requested, enhanced_audio_pause_requested
    enhanced_audio_stop_requested = False
    enhanced_audio_pause_requested = False

def request_enhanced_audio_pause():
    global enhanced_audio_pause_requested
    enhanced_audio_pause_requested = True

def request_enhanced_audio_resume():
    global enhanced_audio_pause_requested
    enhanced_audio_pause_requested = False

def is_enhanced_audio_stop_requested():
    return enhanced_audio_stop_requested

def is_enhanced_audio_pause_requested():
    return enhanced_audio_pause_requested

def sync_play_enhanced_audio(file_path):
    import wave
    import pyaudio

    if is_enhanced_audio_stop_requested():
        print("Enhanced audio playback skipped because stop was requested.")
        return

    wf = wave.open(file_path, 'rb')
    p = pyaudio.PyAudio()
    stream = None
    try:
        buffer_size = 1024
        stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                        channels=wf.getnchannels(),
                        rate=wf.getframerate(),
                        output=True,
                        frames_per_buffer=buffer_size)

        data = wf.readframes(buffer_size)
        while data and len(data) > 0 and not is_enhanced_audio_stop_requested():
            while is_enhanced_audio_pause_requested() and not is_enhanced_audio_stop_requested():
                time.sleep(0.05)
            if is_enhanced_audio_stop_requested():
                break
            stream.write(data)
            data = wf.readframes(buffer_size)
            time.sleep(0)
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
            except Exception:
                pass
            stream.close()
        wf.close()
        p.terminate()

async def send_message_to_enhanced_clients(message):
    """Send message to clients using the enhanced websocket."""
    client_count = 0
    active_count = 0
    
    enhanced_only = isinstance(message, dict) and message.get("action") == "enhanced_state"
    for client in tuple(clients):
        if enhanced_only and not client.scope["path"].endswith("/ws_enhanced"):
            continue
        client_count += 1
        if not is_client_active(client):
            continue
            
        active_count += 1
        try:
            # Check if we're dealing with a WebSocket object
            if hasattr(client, 'send_json') and hasattr(client, 'send_text'):
                if isinstance(message, str):
                    # If it's already a string, send as text
                    await client.send_text(message)
                else:
                    # Otherwise send as JSON
                    await client.send_json(message)
            # If the client doesn't have the expected methods, log an error
            else:
                print(f"Client {client} doesn't support expected WebSocket methods")
                set_client_inactive(client)
        except RuntimeError as e:
            if "websocket.send" in str(e) and "websocket.close" in str(e):
                # WebSocket is already closed
                print(f"Client connection already closed: {e}")
                set_client_inactive(client)
            else:
                # Some other RuntimeError
                print(f"RuntimeError sending message to client: {e}")
                set_client_inactive(client)
        except Exception as e:
            print(f"Error sending message to client: {e}")
            set_client_inactive(client)
    
    # Only log client counts when there's a problem
    if active_count == 0 and client_count > 0:
        print(f"Warning: No active clients to receive message ({client_count} total clients)")

async def record_enhanced_audio_and_transcribe():
    """Record audio and transcribe it using the enhanced transcription model."""
    return await transcribe_audio(
        transcription_model=enhanced_transcription_model,
        use_local=False,  # Enhanced always uses OpenAI API
        send_status_callback=send_message_to_enhanced_clients,
        should_stop_callback=lambda: not enhanced_conversation_active
    )

# Character files also contain chat rules and word-choice instructions.
# Only delivery settings belong in a request to read an already-written reply.
_VOICE_CATEGORIES = {
    "Voice": ("Voice Quality", "Voice Type", "Voice Style"),
    "Pacing": ("Pace", "Speed", "Tempo"),
    "Pronunciation": ("Articulation",),
    "Delivery": ("Speaking Style",),
    "Tone": ("Tone Quality", "Mood Tone"),
    "Inflection": ("Pitch Pattern",),
    "Emphasis": ("Stress", "Focus"),
    "Pauses": ("Breaks", "Timing"),
    "Emotion": ("Emotional Tone", "Feeling"),
}
_VOICE_FIELDS = {
    label: category
    for category, aliases in _VOICE_CATEGORIES.items()
    for label in (category, *aliases)
}

# A label can follow a closing quote or appear mid-sentence.
_MOOD_LABEL = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, _VOICE_FIELDS)) + r"):")
# A separate chat sentence or non-vocal field can follow the last direction.
# Keep continuations such as "ALMOST ADEQUATE! followed immediately by ...".
_MOOD_END = re.compile(
    r"\n|(?<=\.)\s+|(?<=[!?])\s+(?=[A-Z])"  # New line or sentence
    r"|(?<!\S)[A-Z]\w*(?: [A-Z]\w*)*:"  # Other labels, including Word Choice
)


def _mood_directions(mood):
    parts = _MOOD_LABEL.split(mood)
    for label, section in zip(parts[1::2], parts[2::2]):
        value = _MOOD_END.split(section, maxsplit=1)[0].strip()
        if value:
            yield _VOICE_FIELDS[label], value


def _voice_instructions(character, detected_mood):
    """Keep vocal directions separate from the character's conversational prompt."""
    if not character:
        return ""
    directory = Path(characters_folder) / character
    delivery = {}
    try:
        prompt = (directory / f"{character}.txt").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        prompt = ""
    for line in prompt.partition("VOICE INSTRUCTIONS:")[2].splitlines():
        line = line.strip().lstrip("-• ").strip()
        if not line:
            continue
        label, _, value = line.partition(":")
        if label in ("Word Choice", "Vocabulary", "Language"):
            continue
        if label not in _VOICE_FIELDS:
            break
        if value.strip():
            delivery[_VOICE_FIELDS[label]] = value.strip()

    # Mood files put chat directions and vocal directions in the same string.
    if detected_mood:
        try:
            moods = json.loads((directory / "prompts.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            moods = {}
        mood = moods.get(detected_mood) if isinstance(moods, dict) else None
        if isinstance(mood, str):
            delivery.update(_mood_directions(mood))
    return "\n".join(f"{key}: {value}" for key, value in delivery.items())


async def enhanced_text_to_speech(text, detected_mood=None):
    """Speak the filtered reply using hosted OpenAI speech and character delivery."""
    global enhanced_audio_playing

    if not text.strip() or is_enhanced_audio_stop_requested():
        return
    playback = None
    try:
        await send_message_to_enhanced_clients({"action": "ai_start_speaking"})
        await synthesize_speech(
            text,
            ENHANCED_AUDIO_PATH,
            voice=enhanced_voice,
            speed=enhanced_speed,
            instructions=_voice_instructions(get_current_character(), detected_mood),
        )
        if is_enhanced_audio_stop_requested():
            return
        enhanced_audio_playing = True
        await send_message_to_enhanced_clients({"action": "audio_actually_playing"})
        playback = asyncio.create_task(
            asyncio.to_thread(sync_play_enhanced_audio, str(ENHANCED_AUDIO_PATH))
        )
        await asyncio.shield(playback)
    except asyncio.CancelledError:
        # Cancelling to_thread cannot interrupt a blocking device write. Keep
        # the stop flag set until the worker closes the stream and the WAV.
        request_enhanced_audio_stop()
        if playback is not None:
            await asyncio.gather(playback, return_exceptions=True)
        raise
    except Exception as exc:
        detail = str(exc) if isinstance(exc, SpeechError) else "Could not generate or play OpenAI speech."
        await send_message_to_enhanced_clients({"action": "error", "message": f"TTS Error: {detail}"})
    finally:
        enhanced_audio_playing = False
        request_enhanced_audio_resume()
        await send_message_to_enhanced_clients({"action": "ai_stop_speaking"})


async def enhanced_conversation_loop():
    """Main conversation loop for the enhanced interface."""
    global enhanced_conversation_active, conversation_history

    try:
        # Keep context of the conversation
        local_conversation_history = []
        
        # Check if there's any history to load - only load if there's actual content
        if conversation_history and len(conversation_history) > 0:
            local_conversation_history = conversation_history.copy()
            
            # Display the conversation history in the UI
            for msg in local_conversation_history:
                if msg["role"] == "user":
                    await send_message_to_enhanced_clients({
                        "message": f"You: {msg['content']}"
                    })
                elif msg["role"] == "assistant":
                    await send_message_to_enhanced_clients({
                        "message": msg['content']
                    })
        
        character_name = get_current_character()
        character_prompt_file = os.path.join(characters_folder, character_name, f"{character_name}.txt")
        # character_audio_file = os.path.join(characters_folder, character_name, f"{character_name}.wav")
        
        base_system_message_template = open_file(character_prompt_file)
        
        # Don't automatically show a greeting message
        # Instead, show character selection confirmation similar to main page
        await send_message_to_enhanced_clients({"message": f"Character: {character_name.replace('_', ' ')}", "type": "system-message"})
        
        # Check if this is a story/game character for special handling
        is_story_character = character_name.startswith("story_") or character_name.startswith("game_")
        
        # Function to save history based on character type
        async def save_history():
            if is_story_character:
                # Save to character-specific history file for story/game characters
                # Ensure the character directory exists
                character_dir = os.path.join(characters_folder, character_name)
                os.makedirs(character_dir, exist_ok=True)
                
                save_character_specific_history(local_conversation_history, character_name)
            else:
                # Save to global history file for standard characters
                save_conversation_history(local_conversation_history)
                
        # Main conversation loop
        while enhanced_conversation_active:
            try:
                # Update client status
                await send_message_to_enhanced_clients({"action": "status", "status": "ready"})
                
                # Show listening animation
                await send_message_to_enhanced_clients({"action": "mic", "status": "listening"})
                
                # Wait for user to speak
                user_input = await record_enhanced_audio_and_transcribe()

                if not enhanced_conversation_active:
                    break
                
                # Check if there was an error in transcription
                if not user_input or user_input == "ERROR":
                    print("Error transcribing audio or no speech detected")
                    await send_message_to_enhanced_clients({"action": "mic", "status": "off"})
                    await send_message_to_enhanced_clients({"message": "No speech detected or there was an error. Please try again.", "type": "system-message"})
                    continue
                
                # Print user input to CLI with "You:" prefix
                print("\033[96mYou:", user_input + "\033[0m")  # Cyan text for user messages
                
                # Display user message
                await send_message_to_enhanced_clients({"message": f"You: {user_input}"})
                await send_message_to_enhanced_clients({"action": "mic", "status": "processing"})
                
                # Check for quit commands
                words = user_input.lower().split()
                if any(phrase.lower().rstrip('.') == word for phrase in QUIT_PHRASES for word in words):
                    await send_message_to_enhanced_clients({"message": "Conversation ended.", "type": "system-message"})
                    break
                
                # Add user input to conversation history
                local_conversation_history.append(
                    add_message_timestamp({"role": "user", "content": user_input})
                )
                
                # Detect user mood from input (if enabled)
                detected_mood = analyze_mood(user_input)
                
                # If mood is detected, try to load a custom prompt for that mood
                mood_prompt = ""
                character_prompts_path = os.path.join(characters_folder, character_name, 'prompts.json')
                
                try:
                    if os.path.exists(character_prompts_path):
                        with open(character_prompts_path, 'r', encoding='utf-8') as f:
                            mood_prompts = json.load(f)
                            mood_prompt = mood_prompts.get(detected_mood, "")
                            
                            # Only print detailed prompt info if DEBUG is enabled
                            if DEBUG:
                                print(f"Loaded mood prompts for character: {character_name}")
                                print(f"Selected prompt for {character_name} ({detected_mood}): {mood_prompt[:50]}...")
                except Exception as e:
                    if DEBUG:
                        print(f"Error loading character prompts: {str(e)}")
                    
                # Get response from LLM
                response_now = datetime.now()
                base_system_message = render_prompt_template(
                    base_system_message_template,
                    now=response_now,
                )
                if is_story_character:
                    base_system_message = augment_story_system_message(
                        base_system_message,
                        local_conversation_history,
                        response_now,
                    )
                ai_response = await enhanced_chat_completion(
                    user_input, 
                    base_system_message, 
                    mood_prompt,
                    local_conversation_history[:-1] if len(local_conversation_history) > 1 else None
                )
                
                # Keep the raw response for conversation history / UI; build a
                # separate TTS-bound string that runs through the per-character
                # tts_filter.json (if any) and then sanitize_response. This way
                # structured lines like SCENE CLOCK / ARRIVAL remain in LLM
                # context for continuity but are skipped during speech.
                ai_response_raw = ai_response
                if is_story_character:
                    ai_response_raw = enforce_story_response_headers(
                        ai_response_raw,
                        base_system_message_template,
                        local_conversation_history,
                        response_now,
                    )
                tts_source = apply_tts_filter(ai_response_raw, character_name)
                ai_response_tts = sanitize_response(tts_source)

                # Don't display the AI response in the UI yet - will be displayed after audio finishes

                # Add to conversation history (use the display/raw form)
                local_conversation_history.append(
                    add_message_timestamp(
                        {"role": "assistant", "content": ai_response_raw},
                        when=response_now,
                    )
                )
                
                # Manage conversation history size - keep last 30 messages for global history and 100 for stories and games
                if character_name.startswith("story_") or character_name.startswith("game_"):
                    if len(local_conversation_history) > 100:
                        local_conversation_history = local_conversation_history[-100:]
                else:
                    if len(local_conversation_history) > 30:
                        local_conversation_history = local_conversation_history[-30:]
                
                # Update conversation history
                conversation_history = local_conversation_history.copy()
                
                # Save history based on character type
                await save_history()

                # Let the UI inspect the raw response while TTS is still
                # speaking. The normal chat bubble remains queued until audio
                # ends, preserving the existing turn timing.
                await send_message_to_enhanced_clients({
                    "action": "live_context",
                    "message": ai_response_raw
                })
                
                # Convert text to speech and play audio (uses filtered+sanitized text)
                await enhanced_text_to_speech(ai_response_tts, detected_mood)

                # Now that audio is finished, display the full (unfiltered) message in the UI
                await send_message_to_enhanced_clients({
                    "message": ai_response_raw
                })
                
                # Remove the "processing" animation once response is complete
                await send_message_to_enhanced_clients({"action": "mic", "status": "off"})
                
            except asyncio.CancelledError:
                print("Task was cancelled")
                break
            except Exception as e:
                print(f"Error in enhanced conversation loop: {e}")
                await send_message_to_enhanced_clients({"message": f"Error processing request: {str(e)}", "type": "error-message"})
                await send_message_to_enhanced_clients({"action": "mic", "status": "off"})
                
        # Final save when conversation ends
        await save_history()
                
    except Exception as e:
        print(f"Error in enhanced conversation loop: {e}")
    finally:
        # Always make sure to turn off the mic status indicator
        try:
            await send_message_to_enhanced_clients({"action": "mic", "status": "off"})
        except:
            pass
        
        # On voice exit, update the controls before another Start can run.
        # Explicit Stop already holds the lock and handles its own notification.
        if enhanced_conversation_active:
            async with _conversation_lock:
                enhanced_conversation_active = False
                await send_message_to_enhanced_clients({"action": "conversation_stopped"})

async def enhanced_chat_completion(prompt, system_message, mood_prompt, conversation_history=None):
    """Get chat completion from OpenAI using the specified model."""
    try:
        # Import required libraries
        import aiohttp
        import os
        import json
        
        # Get API key
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            return "API key missing. Please set OPENAI_API_KEY in your environment."
        
        # Calculate token limit based on character limit Approximate token conversion, So if MAX_CHAR_LENGTH is 500, then 500 * 4 // 3 = 666 tokens
        token_limit = min(4000, MAX_CHAR_LENGTH * 4 // 3)

        # Use the selected model
        model = enhanced_model
        
        # Combine the system message with mood prompt from sentiment analysis
        combined_system_message = f"{system_message}\n{mood_prompt}"
        
        # Print streamlined debug information only if DEBUG is enabled
        if DEBUG:
            print(f"Chat model: {model} | System prompt length: {len(combined_system_message)} chars")
        
        # Prepare the messages for the API call
        messages = [
            {"role": "system", "content": combined_system_message}
        ]
        
        # If conversation history is provided, add it to the messages
        if conversation_history:
            # Find name-related information in conversation history
            name_info = ""
            for msg in conversation_history:
                if msg["role"] == "user" and ("my name is" in msg["content"].lower() or "i am" in msg["content"].lower() or "i'm" in msg["content"].lower()):
                    name_info = msg["content"]
                    break
            
            # If name information was found, add it at the beginning for context
            if name_info:
                # Add a summary note about user identity 
                identity_note = {"role": "system", "content": f"Note: The user previously shared: \"{name_info}\". Remember this context."}
                messages.insert(1, identity_note)
                
                # Debug log about user identity if DEBUG is enabled
                if DEBUG:
                    print(f"Added user identity context: {name_info[:40]}...")
            
            # Now add all the conversation history
            messages.extend(history_for_model(conversation_history))
            
        # Add the current user prompt
        messages.append({"role": "user", "content": prompt})
        
        # Set up the API request
        url = OPENAI_CHAT_URL
        headers = {
            "Authorization": f"Bearer {openai_api_key}",
            "Content-Type": "application/json"
        }
        
        payload = build_openai_chat_payload(
            model=model,
            messages=messages,
            max_completion_tokens=token_limit,
            stream=True,
        )
        
        # Variable to store the full response
        full_response = ""
        
        # Make the API call with streaming
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=payload, timeout=45) as response:
                if response.status == 200:
                    print("Starting OpenAI stream...")
                    line_buffer = ""
                    
                    # Process the streaming response
                    async for line in response.content:
                        if not line:
                            continue
                            
                        # Decode the line
                        line = line.decode('utf-8').strip()
                        
                        # OpenAI streaming format starts with "data: "
                        if line.startswith("data:"):
                            line = line[5:].strip()
                            
                        # Skip empty lines or "[DONE]" marker
                        if not line or line == "[DONE]":
                            continue
                            
                        try:
                            # Parse the JSON chunk
                            chunk = json.loads(line)
                            delta_content = chunk['choices'][0]['delta'].get('content', '')
                            
                            if delta_content:
                                line_buffer += delta_content
                                if '\n' in line_buffer:
                                    lines = line_buffer.split('\n')
                                    for line in lines[:-1]:
                                        print(NEON_GREEN + line + RESET_COLOR)
                                        full_response += line + '\n'
                                    line_buffer = lines[-1]
                        except json.JSONDecodeError:
                            continue
                            
                    # Print any remaining content in the buffer
                    if line_buffer:
                        print(NEON_GREEN + line_buffer + RESET_COLOR)
                        full_response += line_buffer
                        
                    print("\nOpenAI stream complete.")
                    print(f"enhanced_chat_completion completed. Response length: {PINK}{len(full_response)}{RESET_COLOR}")
                    return full_response
                else:
                    error_text = await response.text()
                    print(f"Error from OpenAI Chat API: {error_text}")
                    return f"Chat API error: {response.status} - {error_text}"
        
    except Exception as e:
        print(f"Error in enhanced chat completion: {e}")
        return f"Error: {str(e)}"

async def start_enhanced_conversation(character=None, speed=None, model=None, voice=None, ttsModel=None, transcriptionModel=None):
    """Start only after the previous conversation has finished stopping."""
    async with _conversation_lock:
        if enhanced_conversation_active:
            result = {"status": "already_running"}
        else:
            result = await _start_enhanced_conversation(character, speed, model, voice, transcriptionModel)

        # Keep settings and playback events on the same ordered WebSocket.
        await send_message_to_enhanced_clients({"action": "enhanced_state", **enhanced_session_state()})
        return result


async def _start_enhanced_conversation(character, speed, model, voice, transcriptionModel):
    global enhanced_conversation_active, enhanced_conversation_task, enhanced_speed, enhanced_voice, enhanced_model, enhanced_transcription_model, conversation_history
    reset_enhanced_audio_controls()

    # Track previous character for history management
    previous_character = get_current_character()
    
    # Set character if provided
    if character:
        from .shared import set_current_character
        set_current_character(character)
    
    # Get current character after setting
    current_character = get_current_character()
    
    # Check if we're switching characters
    is_character_switch = previous_character != current_character
    if is_character_switch:
        # Save previous character's history if it was a story/game character
        is_previous_story_character = previous_character.startswith("story_") or previous_character.startswith("game_")
        if is_previous_story_character and conversation_history:
            # Save the previous character's history before we clear it
            save_character_specific_history(conversation_history, previous_character)
        
        # Always clear history when switching characters to prevent mixing
        conversation_history.clear()
        
        # Also delete the global history file
        history_file = "conversation_history.txt"
        if os.path.exists(history_file):
            os.remove(history_file)
            
        # Create empty history file
        with open(history_file, "w", encoding="utf-8") as f:
            pass
        
        # Send a message to clear the UI
        try:
            await send_message_to_enhanced_clients({
                "action": "clear_character_switch",
                "message": f"Switching to character: {current_character.replace('_', ' ')}",
                "type": "system-message"
            })
        except Exception as e:
            print(f"Error sending character switch message: {e}")
    
    enhanced_speed = normalize_hosted_speed(speed if speed is not None else os.getenv("VOICE_SPEED"))
        
    # Set model if provided
    if model:
        enhanced_model = normalize_openai_model(model, hosted=True)
        
    # Older clients still send ttsModel. Enhanced always uses hosted speech.
    if voice is not None:
        enhanced_voice = normalize_hosted_voice(voice)
        
    # Set transcription model if provided
    if transcriptionModel:
        enhanced_transcription_model = transcriptionModel
    
    # Check if this is a story or game character
    is_story_character = current_character.startswith("story_") or current_character.startswith("game_")
    
    # Handle history based on character type
    if is_story_character:
        # For story/game characters: load from character-specific file
        loaded_history = load_character_specific_history(current_character)
        # Clear existing history to ensure we only have the loaded history
        conversation_history.clear()
        if loaded_history:
            conversation_history.extend(loaded_history)
        else:
            print("No previous character-specific history found, starting fresh")
    else:
        # For standard characters: ensure history is cleared
        # Only reload from global file if it exists and has content
        history_file = "conversation_history.txt"
        # Make sure in-memory history is clear
        conversation_history.clear()
        
        if os.path.exists(history_file) and os.path.getsize(history_file) > 0:
            # File exists and has content, load it
            try:
                temp_history = []
                with open(history_file, "r", encoding="utf-8") as file:
                    current_role = None
                    current_content = ""
                    
                    for line in file:
                        line = line.strip()
                        if not line:  # Skip empty lines
                            continue
                            
                        if line.startswith("User:"):
                            # Save previous message if exists
                            if current_role:
                                temp_history.append({"role": current_role, "content": current_content.strip()})
                            
                            # Start new user message
                            current_role = "user"
                            current_content = line[5:].strip()
                        elif line.startswith("Assistant:"):
                            # Save previous message if exists
                            if current_role:
                                temp_history.append({"role": current_role, "content": current_content.strip()})
                            
                            # Start new assistant message
                            current_role = "assistant"
                            current_content = line[10:].strip()
                        else:
                            # Continue previous message
                            current_content += "\n" + line
                    
                    # Add the last message
                    if current_role:
                        temp_history.append({"role": current_role, "content": current_content.strip()})
                
                # Add loaded messages to conversation history
                conversation_history.extend(temp_history)
            except Exception as e:
                print(f"Error loading global history: {e}")
        else:
            # File doesn't exist or is empty
            conversation_history = []
    
    # Drop any finished task handle
    if enhanced_conversation_task and enhanced_conversation_task.done():
        enhanced_conversation_task = None

    # Run on uvicorn's event loop only. A second asyncio.run() in a thread shares stdout/pipes with
    # the Proactor loop on Windows and can trigger _ProactorBaseWritePipeTransport assertions.
    enhanced_conversation_active = True
    enhanced_conversation_task = asyncio.create_task(
        enhanced_conversation_loop(),
        name="enhanced-conversation",
    )

    def _clear_enhanced_task(t: asyncio.Task) -> None:
        global enhanced_conversation_task
        if enhanced_conversation_task is t:
            enhanced_conversation_task = None
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None:
            print(f"Enhanced conversation task error: {exc}")

    enhanced_conversation_task.add_done_callback(_clear_enhanced_task)

    return {"status": "started"}

async def stop_enhanced_conversation():
    """Stop the currently running enhanced conversation."""
    global enhanced_conversation_active, enhanced_conversation_task

    async with _conversation_lock:
        enhanced_conversation_active = False
        request_enhanced_audio_stop()
        task = enhanced_conversation_task
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        enhanced_conversation_task = None

        await send_message_to_enhanced_clients({
            "message": "Conversation stopped.",
            "action": "conversation_stopped",
        })
        return {"status": "stopped"}


async def pause_enhanced_audio_playback():
    if not enhanced_audio_playing or is_enhanced_audio_stop_requested():
        return {"status": "not_playing"}
    request_enhanced_audio_pause()
    await send_message_to_enhanced_clients({"action": "audio_paused"})
    return {"status": "paused"}

async def resume_enhanced_audio_playback():
    request_enhanced_audio_resume()
    await send_message_to_enhanced_clients({"action": "audio_resumed"})
    return {"status": "resumed"}
