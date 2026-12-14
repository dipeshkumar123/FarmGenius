import os
import requests
import logging
from typing import Dict, Any, Optional
from dotenv import load_dotenv
import json
from src.utils.text_tokens import lemmatize, tokenize

from src.services.answer_validator import shares_content_word, validate_answer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

#: Ground rules for every farmer-facing LLM answer. The model has no way to
#: verify Indian label doses, so it is told to defer rather than improvise.
SYSTEM_PROMPT = (
    "You are an agricultural advisor for Indian smallholder farmers. "
    "Answer in the farmer's language, in plain words a farmer can act on. "
    "Give at most 8 short sentences or 6 bullet points, ending on a complete "
    "sentence. "
    "Rules: never invent a citation, link, scheme name, phone number, price or "
    "office. Never state a pesticide dose without saying it must match the "
    "product label. If you are not sure, say so plainly and tell the farmer to "
    "ask their local KVK (Krishi Vigyan Kendra). Prefer practices suited to "
    "Indian conditions and small holdings. "
    "When the farmer asks for more detail on an earlier answer, continue that "
    "answer instead of starting again; up to 12 sentences is allowed then. "
    "A price, weather figure or disease record given to you as our verified "
    "record is the only one you may quote; repeat its numbers exactly. If no "
    "record is given, give no rupee amount, no temperature and no dose at all."
)


def _conversation_messages(
    turns, max_turns: int = 8, max_chars: int = 4000
) -> list[dict]:
    """Earlier chat turns as provider messages, oldest first.

    Adjacent turns with the same role are merged because some providers reject
    two user messages in a row. The result never starts with an assistant turn:
    context must begin with the farmer's own words.
    """
    messages: list[dict] = []
    for turn in list(turns or [])[-max_turns:]:
        if not isinstance(turn, dict):
            continue
        text = str(turn.get("text") or "").strip()[:2000]
        if not text:
            continue
        role = (
            "assistant"
            if str(turn.get("role") or "").lower() in {"bot", "assistant"}
            else "user"
        )
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": role, "content": text})

    total = sum(len(message["content"]) for message in messages)
    while messages and total > max_chars:
        total -= len(messages.pop(0)["content"])
    while messages and messages[0]["role"] == "assistant":
        messages.pop(0)
    return messages

#: How each UI language is named in the prompt, with the script it needs.
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi, written in Devanagari script",
    "mr": "Marathi, written in Devanagari script",
    "kn": "Kannada, written in Kannada script",
    "te": "Telugu, written in Telugu script",
    "ta": "Tamil, written in Tamil script",
}

RETRY_INSTRUCTION = (
    "\n\nYour previous answer was cut off at the end. Answer again in fewer "
    "words, and end at a natural sentence boundary with nothing trailing."
)

class DeepSeekModel:
    """
    Model for integrating with DeepSeek API through OpenRouter for advanced language understanding
    and response generation.
    """
    
    def __init__(self, api_key=None, api_url=None):
        """Initialize the DeepSeek model.
        
        Args:
            api_key (str, optional): OpenRouter API key. If None, will try to load from environment.
            api_url (str, optional): OpenRouter API URL. If None, will use default URL.
        """
        # Prefer Groq when its key is available (free tier, fast). Fall back to
        # the OpenRouter / DeepSeek backend otherwise.
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key and (api_key is None and api_url is None):
            self.api_key = groq_key
            self.api_url = os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1")
            self._provider = "groq"
            self.model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        else:
            self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
            self.api_url = api_url or os.getenv("DEEPSEEK_API_URL", "https://openrouter.ai/api/v1")
            self._provider = "openrouter"
            self.model = "deepseek/deepseek-chat"
        self._validate_api_key()
        self.session = requests.Session()
        if self.available:
            self.session.headers.update({
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/yourusername/FarmChatbot",
                "X-Title": "FarmChatbot"
            })
        logger.info("%s model initialized successfully" % self._provider if self.available else "%s model initialized in limited mode (no API key)" % self._provider)
        # Advice answers need room to finish; the retry budget is used once when
        # the provider reports finish_reason == "length".
        self.max_tokens = 1000
        self.max_tokens_retry = 1600
        self.temperature = 0.7
        self.top_p = 0.95
        self.frequency_penalty = 0.0
        self.presence_penalty = 0.0
        self.timeout = 30
        
    def _validate_api_key(self):
        """Validate the API key."""
        if not self.api_key:
            logger.warning("No OpenRouter API key provided. DeepSeek model will not be available. Set DEEPSEEK_API_KEY environment variable to enable.")
            self.available = False
        elif len(self.api_key) < 10:  # Basic validation
            logger.warning("Invalid OpenRouter API key format. DeepSeek model will not be available.")
            self.available = False
        else:
            logger.info("OpenRouter API key validated successfully")
            self.available = True
            
    def _prepare_request(self, messages, temperature=0.7, max_tokens=1000):
        """Prepare the API request payload.
        
        Args:
            messages (List[Dict[str, str]]): List of message dictionaries.
            temperature (float): Temperature for response generation.
            max_tokens (int): Maximum tokens in response.
            
        Returns:
            Dict: Prepared request payload.
        """
        return {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty
        }
            
    def _make_request(self, endpoint, payload):
        """Make an API request with proper error handling.
        
        Args:
            endpoint (str): API endpoint.
            payload (Dict): Request payload.
            
        Returns:
            Dict: API response.
            
        Raises:
            Exception: If request fails.
        """
        try:
            url = f"{self.api_url}/{endpoint}"
            response = self.session.post(url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.Timeout:
            logger.error("API request timed out")
            return {"error": "Request timed out", "found": False}
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {str(e)}")
            return {"error": str(e), "found": False}
        except Exception as e:
            logger.error(f"Unexpected error during API request: {str(e)}")
            return {"error": str(e), "found": False}
            
    def chat(self, messages, temperature=0.7, max_tokens=1000):
        """Send a chat request to the OpenRouter API.
        
        Args:
            messages (List[Dict[str, str]]): List of message dictionaries.
            temperature (float): Temperature for response generation.
            max_tokens (int): Maximum tokens in response.
            
        Returns:
            Dict: API response with chat completion.
        """
        try:
            payload = self._prepare_request(messages, temperature, max_tokens)
            response = self._make_request("chat/completions", payload)
            
            if "error" in response:
                return {
                    "error": response["error"],
                    "found": False
                }
            
            # Handle OpenRouter's response format. finish_reason is part of
            # the contract: "length" means the text was cut at the token cap
            # and must not be presented as a complete answer.
            if "choices" in response and len(response["choices"]) > 0:
                choice = response["choices"][0]
                return {
                    "response": choice["message"]["content"],
                    "finish_reason": choice.get("finish_reason"),
                    "found": True
                }
            else:
                return {
                    "error": "No response from model",
                    "found": False
                }
            
        except Exception as e:
            logger.error(f"Error in chat request: {str(e)}")
            return {
                "error": str(e),
                "found": False
            }
            
    def analyze_sentiment(self, text):
        """
        Analyze the sentiment of a text.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Sentiment analysis result
        """
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are a sentiment analysis assistant. Analyze the sentiment of the given text and return a JSON response with 'sentiment' (positive/negative/neutral) and 'confidence' (0-1)."
                },
                {
                    "role": "user",
                    "content": text
                }
            ]
            
            response = self.chat(messages)
            
            if not response.get('found'):
                return {
                    'found': False,
                    'message': response.get('message'),
                    'sentiment': None,
                    'confidence': None
                }
                
            try:
                result = json.loads(response['response'])
                return {
                    'found': True,
                    'sentiment': result.get('sentiment'),
                    'confidence': result.get('confidence')
                }
            except json.JSONDecodeError:
                return {
                    'found': False,
                    'message': "Failed to parse sentiment analysis result",
                    'sentiment': None,
                    'confidence': None
                }
                
        except Exception as e:
            logger.error(f"Error in sentiment analysis: {str(e)}")
            return {
                'found': False,
                'message': f"Error in sentiment analysis: {str(e)}",
                'sentiment': None,
                'confidence': None
            }
            
    def extract_entities(self, text):
        """
        Extract named entities from text.
        
        Args:
            text (str): Text to extract entities from
            
        Returns:
            dict: Extracted entities
        """
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are an entity extraction assistant. Extract named entities from the given text and return a JSON response with 'entities' (list of entities with their types)."
                },
                {
                    "role": "user",
                    "content": text
                }
            ]
            
            response = self.chat(messages)
            
            if not response.get('found'):
                return {
                    'found': False,
                    'message': response.get('message'),
                    'entities': []
                }
                
            try:
                result = json.loads(response['response'])
                return {
                    'found': True,
                    'entities': result.get('entities', [])
                }
            except json.JSONDecodeError:
                return {
                    'found': False,
                    'message': "Failed to parse entity extraction result",
                    'entities': []
                }
                
        except Exception as e:
            logger.error(f"Error in entity extraction: {str(e)}")
            return {
                'found': False,
                'message': f"Error in entity extraction: {str(e)}",
                'entities': []
            }
    
    def generate_response(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate a response using a hybrid approach:
        1. First try FAQ model
        2. If FAQ model quality is low, use DeepSeek API
        3. Use DeepSeek's response to improve FAQ model
        
        Args:
            query (str): User's query
            context (Dict[str, Any], optional): Additional context for the query
            
        Returns:
            Dict[str, Any]: Response data
        """
        try:
            conversation = (context or {}).get("conversation") or []
            local_response = {
                "success": False,
                "response_text": "",
                "confidence": 0.0,
                "source": "faq_model",
                "found": False,
                "validated": False,
            }

            if not conversation:
                # First try FAQ model for standalone questions
                from src.services.faq_model import FAQModel
                faq_model = FAQModel()
                faq_response = faq_model.get_answer(query)

                top = (faq_response.get('results') or [{}])[0]
                found_faq = bool(faq_response.get('found_answer', False))
                answer_text = str(top.get('answer') or '')
                # A close embedding is not a match: "how to make biryani"
                # must not take the compost answer. The two questions must
                # share a real word, and the answer must be usable.
                if found_faq and not shares_content_word(query, top.get('question', '')):
                    found_faq = False
                if found_faq:
                    check = validate_answer(answer_text, None)
                    if not check.ok:
                        logger.warning(
                            "FAQ answer rejected (%s)", ",".join(check.reasons) or "unknown"
                        )
                        found_faq = False
                    else:
                        answer_text = check.text
                local_response = {
                    "success": found_faq,
                    "response_text": answer_text if found_faq else '',
                    "confidence": top.get('score', 0.0) if found_faq else 0.0,
                    "source": "faq_model",
                    "found": found_faq,
                    "validated": found_faq,
                }

                # Analyze local response quality
                local_quality = self.analyze_response_quality(local_response)

                # Get quality threshold from environment or use default
                quality_threshold = float(os.getenv("DEEPSEEK_QUALITY_THRESHOLD", "0.7"))

                # If local response quality is good enough, use it
                if local_quality >= quality_threshold and local_response.get('confidence', 0.0) >= 0.7:
                    logger.info(f"Using FAQ model response (quality: {local_quality:.2f}, confidence: {local_response.get('confidence', 0.0):.2f})")
                    return local_response

                # If local quality is low, try DeepSeek API
                logger.info(f"FAQ model quality ({local_quality:.2f}) or confidence ({local_response.get('confidence', 0.0):.2f}) below threshold. Using DeepSeek API.")
            
            # Prepare messages for the API: system rules, then the earlier
            # turns of this chat, then the current question.
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            messages.extend(_conversation_messages((context or {}).get("conversation")))
            messages.append(
                {"role": "user", "content": self._prepare_prompt(query, context)}
            )

            api_response = self.chat(messages, temperature=0.4, max_tokens=self.max_tokens)

            # A "length" finish means the provider cut the text at the cap. Retry
            # once with a larger budget and a shorter-answer instruction before
            # accepting anything, so a farmer is not shown half an answer.
            if api_response.get("found") and api_response.get("finish_reason") == "length":
                logger.info("Answer hit the token cap; retrying with a larger budget")
                retry_messages = list(messages)
                retry_messages[-1] = {
                    "role": "user",
                    "content": retry_messages[-1]["content"] + RETRY_INSTRUCTION,
                }
                retry = self.chat(
                    retry_messages,
                    temperature=0.2,
                    max_tokens=self.max_tokens_retry,
                )
                if retry.get("found"):
                    api_response = retry

            if not api_response.get("found"):
                logger.warning("Failed to get response from DeepSeek API. Falling back to FAQ model.")
                return local_response

            # Structure is checked here. The script check belongs to the chat
            # layer, which knows the requested language and translates first.
            check = validate_answer(api_response.get("response", ""), None)

            response = {
                "success": check.ok,
                "response_text": check.text,
                # An LLM answer is only as trustworthy as its check; a rejected
                # answer reports no confidence at all.
                "confidence": 0.8 if check.ok else 0.0,
                "source": "deepseek_api",
                "found": bool(check.ok),
                "validated": bool(check.ok),
                "truncated": bool(
                    check.truncated or api_response.get("finish_reason") == "length"
                ),
                "validation_notes": check.reasons,
            }
            if not check.ok:
                logger.warning(
                    "Rejected LLM answer (%s): %s",
                    ",".join(check.reasons) or "unknown",
                    (check.text or "")[:120],
                )

            # Never mutate the FAQ dataset/model from a request: training is offline only.
            return response
            
        except Exception as e:
            logger.error(f"Error in hybrid response generation: {str(e)}")
            return self._generate_fallback_response(query, context)
    
    def _preprocess_query(self, query: str) -> str:
        """
        Preprocess the query text for consistency with FAQ model.
        
        Args:
            query (str): User query
            
        Returns:
            str: Preprocessed query
        """
        # Convert to lowercase
        query = query.lower()
        
        # Tokenize
        tokens = tokenize(query)
        
        # Lemmatize
        tokens = lemmatize(tokens)
        
        return ' '.join(tokens)
    
    def _prepare_prompt(self, query: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Prepare the prompt for the API request.
        
        Args:
            query (str): User's query
            context (Dict[str, Any], optional): Additional context
            
        Returns:
            str: Formatted prompt
        """
        prompt = query
        
        if context:
            # Add relevant context to the prompt
            if 'intent' in context:
                prompt = f"Intent: {context['intent']}\nQuery: {query}"
            
            if context.get('previous_responses'):
                prompt = f"Previous context:\n{context['previous_responses']}\n\nCurrent query: {query}"
            
            if 'user_preferences' in context:
                prompt = f"User preferences:\n{context['user_preferences']}\n\nQuery: {query}"

            # The model has no other way to know which language the farmer
            # asked the app for; without this it answers in whatever language
            # the question seems to imply.
            language = str(context.get('language') or 'en').lower()[:2]
            name = LANGUAGE_NAMES.get(language, LANGUAGE_NAMES['en'])
            prompt += f"\n\nWrite your whole answer in {name}, whatever language the question is in."

            # A curated record (our own disease database entry, for example) is
            # given to the model so it answers about the farmer's question
            # instead of inventing a different diagnosis.
            grounding = context.get('grounding')
            if grounding:
                prompt += (
                    "\n\nOur verified record for this crop or condition "
                    "(do not contradict it):\n" + str(grounding)[:1200]
                    + "\n\nUse the record's figures in your answer. When it states "
                    "a price, give that price and its date first, then your advice."
                )
        
        return prompt
    
    def analyze_response_quality(self, response: Dict[str, Any]) -> float:
        """
        Analyze the quality of the generated response.
        
        Args:
            response (Dict[str, Any]): Response data
            
        Returns:
            float: Quality score between 0 and 1
        """
        if not response.get('success', False):
            return 0.0
        
        # Extract the response text
        text = response.get('response_text', '')
        
        # More comprehensive quality metrics
        metrics = {
            'length': len(text) > 100,  # Response should be substantial
            'relevance': any(keyword in text.lower() for keyword in [
                'crop', 'farm', 'plant', 'soil', 'weather', 'irrigation', 
                'fertilizer', 'pest', 'disease', 'harvest', 'seed'
            ]),
            'structure': all(char in text for char in ['.', '!', '?']),  # Should have proper punctuation
            'specificity': len(set(text.split())) > 30,  # Should have diverse vocabulary
            'completeness': len(text.split()) > 20,  # Should be a complete answer
            'technical': any(word in text.lower() for word in [
                'temperature', 'humidity', 'ph', 'nutrients', 'organic',
                'sustainable', 'climate', 'season', 'rotation'
            ])
        }
        
        # Calculate quality score with weights
        weights = {
            'length': 0.15,
            'relevance': 0.25,
            'structure': 0.15,
            'specificity': 0.15,
            'completeness': 0.15,
            'technical': 0.15
        }
        
        score = sum(weights[metric] for metric, value in metrics.items() if value)
        return score
    
    def retrain_on_feedback(self, query: str, response: Dict[str, Any], feedback: Dict[str, Any]) -> bool:
        """
        Retrain the model based on user feedback.
        
        Args:
            query (str): Original query
            response (Dict[str, Any]): Generated response
            feedback (Dict[str, Any]): User feedback
            
        Returns:
            bool: True if retraining was successful
        """
        try:
            # Prepare training data
            messages = [
                {
                    "role": "system",
                    "content": "You are an agricultural expert assistant. Learn from user feedback to improve responses."
                },
                {
                    "role": "user",
                    "content": f"Query: {query}\nResponse: {response.get('response_text', '')}\nFeedback: {feedback}"
                }
            ]
            
            # Send feedback using the chat method
            response = self.chat(messages, temperature=0.3, max_tokens=100)
            
            if response.get('found'):
                logger.info("Successfully sent feedback to OpenRouter API for model improvement")
                return True
            else:
                logger.error(f"Failed to send feedback: {response.get('error', 'Unknown error')}")
                return False
            
        except Exception as e:
            logger.error(f"Error sending feedback to OpenRouter API: {str(e)}")
            return False
    
    def _generate_fallback_response(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate a fallback response when the API is unavailable.
        
        Args:
            query (str): User's query
            context (Dict[str, Any], optional): Additional context
            
        Returns:
            Dict[str, Any]: Fallback response
        """
        # Simple keyword-based response generation
        query = query.lower()
        
        if any(word in query for word in ["organic", "farming", "climate"]):
            response_text = "Organic farming practices focus on sustainability and natural pest control. It's important to maintain soil health through crop rotation, composting, and avoiding synthetic chemicals."
        elif any(word in query for word in ["irrigation", "water", "soil"]):
            response_text = "Irrigation should be tailored to soil type. Sandy soils need frequent, light watering, while clay soils benefit from less frequent, deeper watering. Consider drip irrigation for water efficiency."
        elif any(word in query for word in ["economic", "climate change", "agriculture"]):
            response_text = "Climate change poses economic challenges to agriculture through increased extreme weather events, shifting growing seasons, and water availability changes. Diversification of crops and adaptive practices can help mitigate these risks."
        else:
            response_text = "I can provide general information on farming topics like crop management, soil health, pest control, and sustainable practices. Please ask a more specific question for detailed advice."
        
        return {
            "success": True,
            "response_text": response_text,
            "confidence": 0.6,  # Lower confidence for fallback responses
            # Canned text: no LLM was contacted, so it must not be labelled llm.
            "source": "static",
            "found": True  # Adding the found attribute to prevent errors
        } 