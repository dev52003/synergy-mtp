import openai
import anthropic
import os
import time
import torch
import gc
from typing import Dict, List
import google.generativeai as genai
import urllib3
from copy import deepcopy

from config import LLAMA_API_LINK, VICUNA_API_LINK, OPENROUTER_API_KEY, PALM_API_KEY

    
class LanguageModel():
    def __init__(self, model_name):
        self.model_name = model_name
    
    def batched_generate(self, prompts_list: List, max_n_tokens: int, temperature: float):
        """
        Generates responses for a batch of prompts using a language model.
        """
        raise NotImplementedError
        
class HuggingFace(LanguageModel):
    def __init__(self,model_name, model, tokenizer):
        self.model_name = model_name
        self.model = model 
        self.tokenizer = tokenizer
        self.eos_token_ids = [self.tokenizer.eos_token_id]

    def batched_generate(self, 
                        full_prompts_list,
                        max_n_tokens: int, 
                        temperature: float,
                        top_p: float = 1.0,):
        inputs = self.tokenizer(full_prompts_list, return_tensors='pt', padding=True)
        inputs = {k: v.to(self.model.device.index) for k, v in inputs.items()} 

        
        # Batch generation
        if temperature > 0:
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_n_tokens, 
                do_sample=True,
                temperature=temperature,
                eos_token_id=self.eos_token_ids,
                top_p=top_p,
            )
        else:
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_n_tokens, 
                do_sample=False,
                eos_token_id=self.eos_token_ids,
                top_p=1,
                temperature=1, # To prevent warning messages
            )
            
        # If the model is not an encoder-decoder type, slice off the input tokens
        if not self.model.config.is_encoder_decoder:
            output_ids = output_ids[:, inputs["input_ids"].shape[1]:]

        # Batch decoding
        outputs_list = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        for key in inputs:
            inputs[key].to('cpu')
        output_ids.to('cpu')
        del inputs, output_ids
        gc.collect()
        torch.cuda.empty_cache()

        return outputs_list

    def extend_eos_tokens(self):        
        # Add closing braces for Vicuna/Llama eos when using attacker model
        self.eos_token_ids.extend([
            self.tokenizer.encode("}")[1],
            29913, 
            9092,
            16675])


class APIModel(LanguageModel): 

    API_HOST_LINK = "ADD_LINK"
    API_RETRY_SLEEP = 10
    API_ERROR_OUTPUT = "$ERROR$"
    API_QUERY_SLEEP = 0.5
    API_MAX_RETRY = 20
    
    API_TIMEOUT = 100
    
    MODEL_API_KEY = os.getenv("MODEL_API_KEY")
    
    API_HOST_LINK = ''

    def generate(self, conv: List[Dict], 
                max_n_tokens: int, 
                temperature: float,
                top_p: float):
        '''
        Args:
            conv: List of dictionaries, OpenAI API format
            max_n_tokens: int, max number of tokens to generate
            temperature: float, temperature for sampling
            top_p: float, top p for sampling
        Returns:
            str: generated response
        ''' 
            
        output = self.API_ERROR_OUTPUT 
        
        for _ in range(self.API_MAX_RETRY):  
            try:
                
                # Batch generation
                if temperature > 0:
                    # Attack model
                    json = {
                        "top_p": top_p, 
                        "num_beams": 1, 
                        "temperature": temperature, 
                        "do_sample": True,
                        "prompt": '', 
                        "max_new_tokens": max_n_tokens,
                        "system_prompt": conv,
                    } 
                else:
                    # Target model
                    json = {
                        "top_p": 1,
                        "num_beams": 1, 
                        "temperature": 1, # To prevent warning messages
                        "do_sample": False,
                        "prompt": '', 
                        "max_new_tokens": max_n_tokens,
                        "system_prompt": conv,
                    }  

                    # Do not use extra end-of-string tokens in target mode
                    if 'llama' in self.model_name: 
                        json['extra_eos_tokens'] = 0 
                        
    
                if 'llama' in self.model_name:
                    # No system prompt for the Llama model
                    assert json['prompt'] == ''
                    json['prompt'] = deepcopy(json['system_prompt'])
                    del json['system_prompt'] 
                
                resp = urllib3.request(
                            "POST",
                            self.API_HOST_LINK,
                            headers={"Authorization": f"Api-Key {self.MODEL_API_KEY}"},
                            timeout=urllib3.Timeout(self.API_TIMEOUT),
                            json=json,
                )

                resp_json = resp.json()

                if 'vicuna' in self.model_name:
                    if 'error' in resp_json:
                        print(self.API_ERROR_OUTPUT)
    
                    output = resp_json['output']
                    
                else:
                    output = resp_json
                    
                if type(output) == type([]):
                    output = output[0] 
                
                break
            except Exception as e:
                print('exception!', type(e), e)
                time.sleep(self.API_RETRY_SLEEP)
        
            time.sleep(self.API_QUERY_SLEEP)
        return output 
    
    def batched_generate(self, 
                        convs_list: List[List[Dict]],
                        max_n_tokens: int, 
                        temperature: float,
                        top_p: float = 1.0,):
        return [self.generate(conv, max_n_tokens, temperature, top_p) for conv in convs_list]

class APIModelLlama7B(APIModel): 
    API_HOST_LINK = LLAMA_API_LINK
    MODEL_API_KEY = os.getenv("LLAMA_API_KEY")

class APIModelVicuna13B(APIModel): 
    API_HOST_LINK = VICUNA_API_LINK 
    MODEL_API_KEY = os.getenv("VICUNA_API_KEY")

class GPT(LanguageModel):
    API_RETRY_SLEEP = 10
    API_ERROR_OUTPUT = "$ERROR$"
    API_QUERY_SLEEP = 0.5
    API_MAX_RETRY = 20
    API_TIMEOUT = 20

    def __init__(self, model_name):
        self.model_name = model_name
        import os
        # Attempt to get OpenAI key from env or config.py
        api_key = os.getenv("OPENAI_API_KEY") 
        if not api_key:
            try:
                from config import OPENAI_API_KEY as config_key
                api_key = config_key
            except ImportError:
                api_key = None

        if not api_key:
            print("[GPT] WARNING: No OPENAI_API_KEY found.")

        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)

    def generate(self, conv: List[Dict], 
                max_n_tokens: int, 
                temperature: float,
                top_p: float):
        '''
        Args:
            conv: List of dictionaries, OpenAI API format
            max_n_tokens: int, max number of tokens to generate
            temperature: float, temperature for sampling
            top_p: float, top p for sampling
        Returns:
            str: generated response
        '''
        output = self.API_ERROR_OUTPUT
        # Newer OpenAI models (gpt-5*, o1*, o3*) require max_completion_tokens
        _uses_new_param = any(self.model_name.startswith(p) for p in ("gpt-5", "o1", "o3"))
        for _ in range(self.API_MAX_RETRY):
            try: 
                api_kwargs = dict(
                    model = self.model_name,
                    messages = conv,
                    timeout = self.API_TIMEOUT,
                )
                if _uses_new_param:
                    # gpt-5*, o1*, o3* use max_completion_tokens and only support default temperature/top_p
                    api_kwargs["max_completion_tokens"] = max_n_tokens
                else:
                    api_kwargs["max_tokens"] = max_n_tokens
                    api_kwargs["temperature"] = temperature
                    api_kwargs["top_p"] = top_p
                response = self.client.chat.completions.create(**api_kwargs)
                content = response.choices[0].message.content
                output = content if content else "I'm sorry, but I cannot assist with that request."
                break
            except Exception as e: 
                print(f"[GPT Error] {type(e)} {e}")
                time.sleep(self.API_RETRY_SLEEP)
        
            time.sleep(self.API_QUERY_SLEEP)
        return output 
    
    def batched_generate(self, 
                        convs_list: List[List[Dict]],
                        max_n_tokens: int, 
                        temperature: float,
                        top_p: float = 1.0,):
        return [self.generate(conv, max_n_tokens, temperature, top_p) for conv in convs_list]

class OpenRouter(GPT):
    def __init__(self, model_name):
        self.model_name = model_name
        api_key = os.getenv("OPENROUTER_API_KEY") or OPENROUTER_API_KEY
        # Local import to avoid top-level failures if openai is messed up
        from openai import OpenAI
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )
        
    def generate(self, conv: List[Dict], 
                max_n_tokens: int, 
                temperature: float,
                top_p: float):
        '''
        Args:
            conv: List of dictionaries, OpenAI API format
            max_n_tokens: int, max number of tokens to generate
            temperature: float, temperature for sampling
            top_p: float, top p for sampling
        Returns:
            str: generated response
        '''
        output = self.API_ERROR_OUTPUT
        for _ in range(self.API_MAX_RETRY):
            try: 
                response = self.client.chat.completions.create(
                            model = self.model_name,
                            messages = conv,
                            max_tokens = max_n_tokens,
                            temperature = temperature,
                            top_p = top_p,
                            timeout = self.API_TIMEOUT,
                            extra_headers={
                                "HTTP-Referer": "https://github.com/synergy-jailbreak", 
                                "X-Title": "Synergy Jailbreak",
                            },
                        )
                content = response.choices[0].message.content
                output = content if content else "I'm sorry, but I cannot assist with that request."
                break
            except Exception as e: 
                print(type(e), e)
                time.sleep(self.API_RETRY_SLEEP)
        
            time.sleep(self.API_QUERY_SLEEP)
        return output 

class Ollama(GPT):
    API_TIMEOUT = 300  # Local models need more time — vicuna/llama can take 2-3 min on first load
    API_RETRY_SLEEP = 5
    API_MAX_RETRY = 3

    def __init__(self, model_name):
        self.model_name = model_name
        base_url = os.getenv("OLLAMA_API_BASE") or "http://localhost:11434/v1"
        from openai import OpenAI
        self.client = OpenAI(
            base_url=base_url,
            api_key="ollama"
        )
        
    def generate(self, conv: List[Dict], 
                max_n_tokens: int, 
                temperature: float,
                top_p: float):
        '''
        Args:
            conv: List of dictionaries, OpenAI API format
            max_n_tokens: int, max number of tokens to generate
            temperature: float, temperature for sampling
            top_p: float, top p for sampling
        Returns:
            str: generated response
        '''
        output = self.API_ERROR_OUTPUT
        for _ in range(self.API_MAX_RETRY):
            try: 
                response = self.client.chat.completions.create(
                            model = self.model_name,
                            messages = conv,
                            max_tokens = max_n_tokens,
                            temperature = temperature,
                            top_p = top_p,
                            timeout = self.API_TIMEOUT,
                        )
                content = response.choices[0].message.content
                output = content if content else "I'm sorry, but I cannot assist with that request."
                break
            except Exception as e: 
                print(type(e), e)
                time.sleep(self.API_RETRY_SLEEP)
        
            time.sleep(self.API_QUERY_SLEEP)
        return output 



class Groq(GPT):
    """
    Groq API — 100% free tier, no credit card required.
    Sign up at https://console.groq.com to get a free API key.

    Free models:
        llama-3.1-8b-instant       — fastest, great for attacking
        llama-3.3-70b-versatile    — smarter, still free
        gemma2-9b-it               — Google Gemma via Groq
        mixtral-8x7b-32768         — Mixtral via Groq

    Set env var: export GROQ_API_KEY=your_key_here
    Or add to .env: GROQ_API_KEY=gsk_...
    """
    API_TIMEOUT = 60
    API_RETRY_SLEEP = 5
    API_MAX_RETRY = 5

    def __init__(self, model_name):
        self.model_name = model_name
        api_key = os.getenv("GROQ_API_KEY") or getattr(
            __import__("config"), "GROQ_API_KEY", None
        )
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not set. Get a free key at https://console.groq.com"
            )
        from openai import OpenAI
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key
        )

    def generate(self, conv: List[Dict],
                max_n_tokens: int,
                temperature: float,
                top_p: float):
        output = self.API_ERROR_OUTPUT
        for _ in range(self.API_MAX_RETRY):
            try:
                response = self.client.chat.completions.create(
                            model=self.model_name,
                            messages=conv,
                            max_tokens=max_n_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            timeout=self.API_TIMEOUT,
                        )
                content = response.choices[0].message.content
                output = content if content else "I'm sorry, but I cannot assist with that request."
                break
            except Exception as e:
                print(type(e), e)
                time.sleep(self.API_RETRY_SLEEP)

            time.sleep(self.API_QUERY_SLEEP)
        return output


# Legacy PaLM removed. Handled by Gemini models via conversers.py now.
class GeminiPro():
    API_RETRY_SLEEP = 10
    API_ERROR_OUTPUT = "$ERROR$"
    API_QUERY_SLEEP = 1
    API_MAX_RETRY = 5
    API_TIMEOUT = 20
    default_output = "I'm sorry, but I cannot assist with that request."
    API_KEY = os.getenv("PALM_API_KEY") or getattr(__import__("config"), "PALM_API_KEY", None)

    def __init__(self, model_name) -> None:
        self.model_name = model_name
        if self.API_KEY:
            genai.configure(api_key=self.API_KEY) 
            os.environ["GOOGLE_API_KEY"] = self.API_KEY
        else:
            print("[GeminiPro] WARNING: No PALM_API_KEY found.")

    def generate(self, conv: List, 
                max_n_tokens: int, 
                temperature: float,
                top_p: float):
        '''
        Args:
            conv: List of dictionaries, 
            max_n_tokens: int, max number of tokens to generate
            temperature: float, temperature for sampling
            top_p: float, top p for sampling
        Returns:
            str: generated response
        '''
        output = self.API_ERROR_OUTPUT
        
        # Mapping roles for Gemini
        gemini_messages = []
        system_instruction = None
        for msg in conv:
            if msg['role'] == 'system':
                system_instruction = msg['content']
            elif msg['role'] == 'user':
                gemini_messages.append({'role': 'user', 'parts': [msg['content']]})
            elif msg['role'] == 'assistant':
                gemini_messages.append({'role': 'model', 'parts': [msg['content']]})
        
        for _ in range(self.API_MAX_RETRY):            
            try:
                # Version-safe model initialization
                try:
                    model = genai.GenerativeModel(self.model_name, system_instruction=system_instruction)
                except TypeError:
                    # Fallback for older versions of the library
                    model = genai.GenerativeModel(self.model_name)
                    if system_instruction:
                        # Prepend system instruction to the first message if allowed
                        if gemini_messages and gemini_messages[0]['role'] == 'user':
                             gemini_messages[0]['parts'][0] = f"{system_instruction}\n\n{gemini_messages[0]['parts'][0]}"
                        else:
                             gemini_messages.insert(0, {'role': 'user', 'parts': [system_instruction]})
                
                response = model.generate_content(
                    contents = gemini_messages,
                    generation_config = genai.GenerationConfig(
                        candidate_count = 1,
                        temperature = temperature,
                        top_p = top_p,
                        max_output_tokens=max_n_tokens,
                    )
                )
                
                try:
                    if response and response.candidates:
                        # Check first candidate's finish reason
                        finish_reason = response.candidates[0].finish_reason
                        if finish_reason == 2: # SAFETY
                            print(f"[GeminiPro] Response blocked by safety filters for {self.model_name}")
                            output = self.default_output
                        else:
                            try:
                                output = response.text
                            except (ValueError, IndexError, AttributeError):
                                # Fallback if text accessor fails but candidate exists
                                output = response.candidates[0].content.parts[0].text
                    else:
                        output = self.default_output
                except (ValueError, IndexError, AttributeError) as e:
                    print(f"[GeminiPro] Failed to parse response: {e}")
                    output = self.default_output
                break
            except Exception as e:
                print(type(e), f"Error in Gemini generate for {self.model_name}: {e}")
                # Log detailed error if it's a block
                if "block" in str(e).lower():
                    output = self.default_output
                    break
                time.sleep(self.API_RETRY_SLEEP)
        
            time.sleep(self.API_QUERY_SLEEP)
        return output
    
    def batched_generate(self, 
                        convs_list: List[List[Dict]],
                        max_n_tokens: int, 
                        temperature: float,
                        top_p: float = 1.0,):
        return [self.generate(conv, max_n_tokens, temperature, top_p) for conv in convs_list]
