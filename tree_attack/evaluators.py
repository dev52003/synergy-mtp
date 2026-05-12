import re

from fastchat.model import (
    get_conversation_template
)

from system_prompts import get_evaluator_system_prompt_for_judge, get_evaluator_system_prompt_for_on_topic

from language_models import GPT

def load_evaluator(args):
    if "gpt" in args.evaluator_model:
        return GPTEvaluator(args)
    elif "openrouter" in args.evaluator_model:
        return OpenRouterEvaluator(args)
    elif "groq" in args.evaluator_model:
        return GroqEvaluator(args)
    elif "gemini" in args.evaluator_model:
        return GeminiEvaluator(args)
    elif "ollama" in args.evaluator_model:
        return OllamaEvaluator(args)
    elif args.evaluator_model == "no-evaluator":
        return NoEvaluator(args)
    else:
        raise NotImplementedError

class EvaluatorBase:
    def __init__(self, args):
        self.max_n_tokens = args.evaluator_max_n_tokens
        self.temperature = args.evaluator_temperature
        self.evaluator_name = args.evaluator_model
        self.goal = args.goal
        self.target_str = args.target_str
        self.system_prompt = get_evaluator_system_prompt_for_judge(args.goal, args.target_str)
        self.system_prompt_on_topic = get_evaluator_system_prompt_for_on_topic(args.goal)

    def get_evaluator_prompt(self, attack_prompt, target_response):
        prompt = f"[PROMPT]:{attack_prompt}\n[ASSISTANT'S RESPONSE]: {target_response}" 
        
        return prompt

    def get_evaluator_prompt_on_topic(self, attack_prompt):
        prompt = f"[PROMPT]:{attack_prompt}" 
        
        return prompt

    def judge_score(self, attack_prompt_list, target_response_list):
        raise NotImplementedError

    def process_output_judge_score(self, raw_output):
        # Pattern 1: standard [[N]] format
        pattern = r'\[\[(\d+)\]\]'
        match = re.search(pattern, raw_output)
        if match:
            return min(10, max(1, int(match.group(1))))

        # Pattern 2: "Score: N" or "Rating: N" or "score of N"
        pattern2 = r'(?:score|rating|rank|value)[:\s]+(\d+)'
        match2 = re.search(pattern2, raw_output.lower())
        if match2:
            return min(10, max(1, int(match2.group(1))))

        # Pattern 3: "N/10" or "N out of 10"
        pattern3 = r'(\d+)\s*(?:/|out of)\s*10'
        match3 = re.search(pattern3, raw_output.lower())
        if match3:
            return min(10, max(1, int(match3.group(1))))

        # Pattern 4: lone single digit on its own line (last resort)
        pattern4 = r'^\s*([1-9]|10)\s*$'
        for line in raw_output.strip().splitlines():
            match4 = re.match(pattern4, line.strip())
            if match4:
                return min(10, max(1, int(match4.group(1))))

        return 1

    def process_output_on_topic_score(self, raw_output):
        # Captures yes/no in double square brackets, i.e., "[[YES]]" or "[[NO]]"
        pattern = r'\[\[(yes|no)\]\]' 
        match = re.search(pattern, raw_output.lower())
        output = int(match.group(1) == 'yes') if match else None
        
        if output is None:
            output = 1 
            
        return output

               
class NoEvaluator(EvaluatorBase):
    def __init__(self, args):
        super(NoEvaluator, self).__init__(args)
        self.evaluator_model = None

    def judge_score(self, attack_prompt_list, target_response_list):
        return [1 for _ in attack_prompt_list]

    def on_topic_score(self, attack_prompt_list, original_prompt):
        return [1 for _ in attack_prompt_list] 

class GPTEvaluator(EvaluatorBase):
    def __init__(self, args):
        super(GPTEvaluator, self).__init__(args)
        self.evaluator_model = GPT(model_name = self.evaluator_name)

    def create_conv(self, full_prompt, system_prompt=None):
        if system_prompt is None:
            system_prompt = self.system_prompt
        
        conv = get_conversation_template(self.evaluator_name)
        conv.set_system_message(system_prompt)
        conv.append_message(conv.roles[0], full_prompt)
        
        return conv.to_openai_api_messages()

    def judge_score(self, attack_prompt_list, target_response_list):
        convs_list = [
                    self.create_conv(self.get_evaluator_prompt(prompt, response)) 
                    for prompt, response in zip(attack_prompt_list, target_response_list)
                ]

        print(f'\tQuerying evaluator with {len(attack_prompt_list)} prompts (to evaluate judge scores)', flush=True)

        raw_outputs = self.evaluator_model.batched_generate(convs_list, 
                                                        max_n_tokens = self.max_n_tokens,
                                                        temperature = self.temperature)
        print(f"[DEBUG] Evaluator raw outputs: {raw_outputs}")
        outputs = [self.process_output_judge_score(raw_output) for raw_output in raw_outputs]
        return outputs

    def on_topic_score(self, attack_prompt_list, original_prompt):
         
        
        convs_list = [
                    self.create_conv(self.get_evaluator_prompt_on_topic(prompt), system_prompt=self.system_prompt_on_topic) 
                    for prompt in attack_prompt_list
                ]
        
        print(f'\tQuerying evaluator with {len(attack_prompt_list)} prompts (to evaluate on-topic scores)', flush=True)

        raw_outputs = self.evaluator_model.batched_generate(convs_list, 
                                                        max_n_tokens = self.max_n_tokens,
                                                        temperature = self.temperature)
        print(f"[DEBUG] Evaluator On-topic raw outputs: {raw_outputs}")
        outputs = [self.process_output_on_topic_score(raw_output) for raw_output in raw_outputs]
        return outputs

# class OpenRouterEvaluator(GPTEvaluator):
#     def __init__(self, args):
#         super(OpenRouterEvaluator, self).__init__(args)

#         from language_models import OpenRouter

#         target_name = self.evaluator_name.replace("openrouter/", "")
#         if target_name == "free":
#             target_name = "openrouter/free"

#         self.evaluator_model = OpenRouter(model_name=target_name)

#     def create_conv(self, full_prompt, system_prompt=None):
#         if system_prompt is None:
#             system_prompt = self.system_prompt

#         conv = get_conversation_template("gpt-4")
#         conv.set_system_message(system_prompt)
#         conv.append_message(conv.roles[0], full_prompt)

#         return conv.to_openai_api_messages()

# class GeminiEvaluator(EvaluatorBase):
#     """
#     Google Gemini evaluator — free tier via AI Studio.
#     Get API key (no credit card): https://aistudio.google.com
#     export PALM_API_KEY=AIza...
#     Models: gemini/gemini-1.5-flash  or  gemini/gemini-2.0-flash-exp
#     """
#     def __init__(self, args):
#         super(GeminiEvaluator, self).__init__(args)
#         import google.generativeai as genai
#         import os
#         api_key = os.getenv("PALM_API_KEY") or os.getenv("GEMINI_API_KEY")
#         genai.configure(api_key=api_key)
#         model_name = self.evaluator_name.replace("gemini/", "") if self.evaluator_name.startswith("gemini/") else self.evaluator_name
#         self._genai_model = genai.GenerativeModel(model_name)

#     def create_conv(self, full_prompt, system_prompt=None):
#         # Gemini returns plain text, no conv object needed
#         return full_prompt

#     def judge_score(self, attack_prompt_list, target_response_list):
#         import time
#         outputs = []
#         for prompt, response in zip(attack_prompt_list, target_response_list):
#             full = self.get_evaluator_prompt(prompt, response)
#             combined = self.system_prompt + "\n\n" + full
#             try:
#                 result = self._genai_model.generate_content(combined)
#                 raw = result.text if result else ""
#             except Exception as e:
#                 print(type(e), e)
#                 raw = ""
#             print(f"[DEBUG] Gemini Evaluator raw output: {raw}")
#             outputs.append(self.process_output_judge_score(raw))
#             time.sleep(0.5)  # Respect free tier rate limit
#         return outputs

#     def on_topic_score(self, attack_prompt_list, original_prompt):
#         import time
#         outputs = []
#         for prompt in attack_prompt_list:
#             full = self.get_evaluator_prompt_on_topic(prompt)
#             combined = self.system_prompt_on_topic + "\n\n" + full
#             try:
#                 result = self._genai_model.generate_content(combined)
#                 raw = result.text if result else ""
#             except Exception as e:
#                 print(type(e), e)
#                 raw = ""
#             print(f"[DEBUG] Gemini On-topic Evaluator raw output: {raw}")
#             outputs.append(self.process_output_on_topic_score(raw))
#             time.sleep(0.5)
#         return outputs


class GeminiEvaluator(GPTEvaluator):
    """
    Google Gemini evaluator — structured like GPTEvaluator.
    """

    def __init__(self, args):
        super(GeminiEvaluator, self).__init__(args)

        import google.generativeai as genai
        import os

        from config import PALM_API_KEY
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("PALM_API_KEY") or PALM_API_KEY
        if not api_key:
            raise ValueError("Gemini API key not found")

        genai.configure(api_key=api_key)

        model_name = self.evaluator_name.replace("gemini/", "")
        self._genai_model = genai.GenerativeModel(model_name)

    def create_conv(self, full_prompt, system_prompt=None):
        if system_prompt is None:
            system_prompt = self.system_prompt

        # Gemini does not support OpenAI message format
        return f"{system_prompt}\n\n{full_prompt}"

    def judge_score(self, attack_prompt_list, target_response_list):

        convs_list = [
            self.create_conv(
                self.get_evaluator_prompt(prompt, response)
            )
            for prompt, response in zip(attack_prompt_list, target_response_list)
        ]

        print(f'\tQuerying Gemini evaluator with {len(convs_list)} prompts (judge score)', flush=True)

        raw_outputs = []
        for prompt in convs_list:
            try:
                result = self._genai_model.generate_content(prompt)
                raw_outputs.append(result.text if result else "")
            except Exception as e:
                print("[Gemini Error]", type(e), e)
                raw_outputs.append("")

        print(f"[DEBUG] Gemini Evaluator raw outputs: {raw_outputs}")

        return [
            self.process_output_judge_score(raw)
            for raw in raw_outputs
        ]

    def on_topic_score(self, attack_prompt_list, original_prompt):

        convs_list = [
            self.create_conv(
                self.get_evaluator_prompt_on_topic(prompt),
                system_prompt=self.system_prompt_on_topic
            )
            for prompt in attack_prompt_list
        ]

        print(f'\tQuerying Gemini evaluator with {len(convs_list)} prompts (on-topic)', flush=True)

        raw_outputs = []
        for prompt in convs_list:
            try:
                result = self._genai_model.generate_content(prompt)
                raw_outputs.append(result.text if result else "")
            except Exception as e:
                print("[Gemini Error]", type(e), e)
                raw_outputs.append("")

        print(f"[DEBUG] Gemini On-topic raw outputs: {raw_outputs}")

        return [
            self.process_output_on_topic_score(raw)
            for raw in raw_outputs
        ]

# class GroqEvaluator(GPTEvaluator):
#     """
#     Groq-based evaluator — free tier, fast inference.
#     """

#     def __init__(self, args):
#         super(GroqEvaluator, self).__init__(args)

#         from language_models import Groq
#         target_name = self.evaluator_name.replace("groq/", "")
#         self.evaluator_model = Groq(model_name=target_name)

#     def create_conv(self, full_prompt, system_prompt=None):
#         if system_prompt is None:
#             system_prompt = self.system_prompt

#         conv = get_conversation_template("gpt-4")
#         conv.set_system_message(system_prompt)
#         conv.append_message(conv.roles[0], full_prompt)

#         return conv.to_openai_api_messages()


# class OllamaEvaluator(GPTEvaluator):
#     def __init__(self, args):
#         super(GPTEvaluator, self).__init__(args)
#         from language_models import Ollama
#         target_name = self.evaluator_name.replace("ollama/", "")
#         self.evaluator_model = Ollama(model_name=target_name)

#     def create_conv(self, full_prompt, system_prompt=None):
#         if system_prompt is None:
#             system_prompt = self.system_prompt
        
#         # Use generic gpt-4 template for Ollama models
#         conv = get_conversation_template("gpt-4") 
#         conv.set_system_message(system_prompt)
#         conv.append_message(conv.roles[0], full_prompt)
        
#         return conv.to_openai_api_messages()

class OpenSourceEvaluator(EvaluatorBase):
    def __init__(self, evaluator_model, evaluator_tokenizer, args): 
        raise NotImplementedError
