import logging
import os
import re
import json
from datetime import datetime
from dotenv import load_dotenv
from typing import Optional, Dict, Any, List
import uuid

from src.core.config import get_settings
from src.services.faq_model import FAQModel
from src.services.crop_model import CropRecommendationModel, generate_recommendation_text, get_crop_description
from src.services.price_model import CommodityPriceModel
from src.services.weather_model import WeatherModel
from src.services.disease_model import DiseaseModel
from src.services.language_model import LanguageModel
from src.services.voice_model import VoiceModel
from src.services.deepseek_model import DeepSeekModel
from src.services.scheme_catalog import SCHEMES, find_schemes_in_query
from src.services.answer_validator import (
    MIN_NATIVE_SHARE,
    has_stale_data,
    native_share,
    validate_answer,
)
from src.services.learning_store import log_answer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

#: Minimum embedding similarity before a curated FAQ answer is served as-is.
#: Lower scores are word-overlap noise and make the bot look like it is
#: guessing; those questions go on to the LLM instead (or to an honest "ask
#: your KVK" offline).
FAQ_MATCH_THRESHOLD = 0.45

#: Words that turn a disease question into a request for action. Those need an
#: answer about what to do, not our one-line disease record.
_ACTION_ADVICE = re.compile(
    r"\b(?:how (?:do|can|should|to)|what (?:should|do|can) i|control|treat|treatment|"
    r"spray|apply|dose|dosage|fertiliz\w*|organic|prevent|prevention|manage|management|"
    r"save|protect)\b"
    r"|कैसे|इलाज|उपचार|छिड़क|कब|ಮಾಡಬೇಕು|ಹೇಗೆ|ಚಿಕಿತ್ಸೆ|ఎలా|చికిత్స|எப்படி|சிகிச்சை|कसे|उपचार",
    re.IGNORECASE,
)

#: The price question named no crop. Asking for the crop is a useful answer;
#: sending it to the language model is not, because the model cannot price it.
ASK_CROP = {
    'en': "Which crop? Tap its name, or type it — for example wheat, gram or onion.",
    'hi': "कौन सी फसल? नाम दबाएं या लिखें — जैसे गेहूं, चना या प्याज।",
    'kn': "ಯಾವ ಬೆಳೆ? ಹೆಸರನ್ನು ಒತ್ತಿ ಅಥವಾ ಬರೆಯಿರಿ — ಉದಾ. ಗೋಧಿ, ಕಡಲೆ ಅಥವಾ ಈರುಳ್ಳಿ.",
    'te': "ఏ పంట? పేరు నొక్కండి లేదా రాయండి — ఉదా. గోధుమ, శనగ లేదా ఉల్లిపాయ.",
    'ta': "எந்தப் பயிர்? பெயரைத் தட்டுங்கள் அல்லது எழுதுங்கள் — எ.கா. கோதுமை, கொண்டைக்கடலை அல்லது வெங்காயம்.",
    'mr': "कोणते पीक? नाव दाबा किंवा लिहा — उदा. गहू, हरभरा किंवा कांदा.",
}

#: We know the crop but have no quote for it. Say so and point to the mandi.
NO_PRICE = {
    'en': "I have no price for {crop} today. Please check your local mandi or e-NAM for today's rate.",
    'hi': "आज {crop} का भाव मेरे पास नहीं है। कृपया अपनी मंडी या e-NAM पर आज का भाव देखें।",
    'kn': "ಇಂದು {crop} ಬೆಲೆ ನನ್ನ ಬಳಿ ಇಲ್ಲ. ದಯವಿಟ್ಟು ನಿಮ್ಮ ಮಂಡಿ ಅಥವಾ e-NAM ನಲ್ಲಿ ಇಂದಿನ ದರ ನೋಡಿ.",
    'te': "ఈరోజు {crop} ధర నా దగ్గర లేదు. దయచేసి మీ మార్కెట్ లేదా e-NAM లో ఈరోజు ధర చూడండి.",
    'ta': "இன்று {crop} விலை என்னிடம் இல்லை. உங்கள் சந்தை அல்லது e-NAM இல் இன்றைய விலையைப் பாருங்கள்.",
    'mr': "आज {crop} चा भाव माझ्याकडे नाही. कृपया तुमच्या बाजारात किंवा e-NAM वर आजचा दर पहा.",
}

#: Words that turn a price question into a "when should I sell?" question. The
#: local price is given to the model as a fact, and the model adds the advice.
#: A weather question that needs the days ahead, not only the sky now.
OUTLOOK_PATTERN = re.compile(
    r"(?:\bforecast\b|\bnext\b|\bweek\b|\btomorrow\b|\brains?\b|\brainfall\b"
    r"|बारिश|कल|ಮಳೆ|వర్షం|மழை|पाऊस)",
    re.IGNORECASE,
)

_SELL_ADVICE = re.compile(
    r"\bkab\b|\bsell\w*\b|\bbech\w*\b|\bwhen\b.*\b(?:sell|price)\b|\bमंडी कब\b|\bबेच\w*",
    re.IGNORECASE,
)


#: Shown when nothing we can verify is available. Naming the KVK gives the
#: farmer a next step instead of a dead end.
NO_ANSWER = {
    'en': "I don't have a verified answer for that. Please ask your local KVK "
          "(Krishi Vigyan Kendra) or your block agriculture officer.",
    'hi': "इसका सत्यापित उत्तर मेरे पास नहीं है। कृपया अपने नज़दीकी KVK या ब्लॉक "
          "कृषि अधिकारी से पूछें।",
    'kn': "ಇದಕ್ಕೆ ಪರಿಶೀಲಿತ ಉತ್ತರ ನನ್ನ ಬಳಿ ಇಲ್ಲ. ದಯವಿಟ್ಟು ನಿಮ್ಮ ಹತ್ತಿರದ KVK ಅಥವಾ "
          "ಬ್ಲಾಕ್ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಕೇಳಿ.",
    'te': "దీనికి ధృవీకరించిన సమాధానం నా దగ్గర లేదు. దయచేసి మీ సమీప KVK లేదా "
          "బ్లాక్ వ్యవసాయ అధికారిని సంప్రదించండి.",
    'ta': "இதற்கு சரிபார்க்கப்பட்ட பதில் என்னிடம் இல்லை. உங்கள் அருகிலுள்ள KVK "
          "அல்லது வட்டார வேளாண்மை அதிகாரியை அணுகவும்.",
    'mr': "याचे पडताळलेले उत्तर माझ्याकडे नाही. कृपया तुमच्या जवळच्या KVK किंवा "
          "तालुका कृषी अधिकाऱ्यांशी संपर्क साधा.",
}

#: Native-script crop names used by the chat UI's localized quick replies.
#: Maps an English commodity name onto the words farmers actually type.
NATIVE_CROP_ALIASES = {
    'wheat': ('गेहूं', 'गहू', 'ಗೋಧಿ', 'గోధుమ', 'கோதுமை'),
    'rice': ('चावल', 'तांदूळ', 'ಅಕ್ಕಿ', 'బియ్యం', 'அரிசி'),
    'tomato': ('टमाटर', 'टोमॅटो', 'ಟೊಮ್ಯಾಟೊ', 'టమాటో', 'தக்காளி'),
    'potato': ('आलू', 'बटाटा', 'ಆಲೂಗಡ್ಡೆ', 'బంగాళాదుంప', 'உருளைக்கிழங்கு'),
    'corn': ('मक्का', 'मका', 'ಜೋಳ', 'మొక్కజొన్న', 'மக்காச்சோளம்'),
    'cotton': ('कपास', 'कापूस', 'ಹತ್ತಿ', 'పత్తి', 'பருத்தி'),
    'sugarcane': ('गन्ना', 'ऊस', 'ಕಬ್ಬು', 'చెరకు', 'கரும்பு'),
    'soybean': ('सोयाबीन', 'ಸೋಯಾಬೀನ್', 'సోయాబీన్', 'சோயாபீன்'),
    'onion': ('प्याज', 'कांदा', 'ಈರುಳ್ಳಿ', 'ఉల్లిపాయ', 'வெங்காயம்'),
}


def english_crop_names(query: str) -> str:
    """Append English crop names for native-script mentions in ``query``."""
    text = query
    for english_name, aliases in NATIVE_CROP_ALIASES.items():
        if any(alias in query for alias in aliases):
            text += f" {english_name}"
    return text


class FarmChatbot:
    """
    Main chatbot class that orchestrates the different specialized models.
    This is the primary entry point for interacting with the chatbot.
    """
    
    def __init__(self):
        """Initialize the chatbot and its component models."""
        # Load environment variables
        load_dotenv()
        
        # Dictionary to store the conversation history
        self.conversation_history = {}
        
        # Get model paths from environment
        faq_model_path = os.getenv("FAQ_MODEL_PATH", "models/faq_model.pkl")
        crop_model_path = os.getenv("CROP_MODEL_PATH", "models/crop_recommendation_model.pkl")
        
        # Check the use of live data for each component
        use_live_weather = os.getenv("USE_LIVE_WEATHER_DATA", "False").lower() == "true"
        use_live_price = os.getenv("USE_LIVE_PRICE_DATA", "False").lower() == "true"
        use_live_disease = os.getenv("USE_LIVE_DISEASE_DATA", "False").lower() == "true"

        # Initialize DeepSeek model
        try:
            self.deepseek_model = DeepSeekModel()
            logger.info("DeepSeek model initialized")
        except Exception as e:
            logger.error(f"Error initializing DeepSeek model: {str(e)}")
            self.deepseek_model = None

        # Initialize voice model
        try:
            self.voice_model = VoiceModel()
            logger.info("Voice model initialized")
        except Exception as e:
            logger.error(f"Error initializing voice model: {str(e)}")
            self.voice_model = None

        # Initialize language model
        try:
            self.language_model = LanguageModel()
            logger.info("Language model initialized")
        except Exception as e:
            logger.error(f"Error initializing language model: {str(e)}")
            self.language_model = None

        # Initialize FAQ model
        try:
            self.faq_model = FAQModel()
            logger.info("FAQ model initialized")
        except Exception as e:
            logger.error(f"Error initializing FAQ model: {str(e)}")
            self.faq_model = None
        
        # Per-user memory of the last scheme discussed, so follow-up
        # questions ("what documents?") can reuse it.
        self._last_scheme: dict = {}

        # Initialize crop recommendation model
        try:
            self.crop_model = CropRecommendationModel(model_path=crop_model_path)
            logger.info(f"Crop recommendation model initialized from {crop_model_path}")
        except Exception as e:
            logger.error(f"Error initializing crop model: {str(e)}")
            self.crop_model = None
        
        # Initialize price information model
        try:
            # The price service reads live/reference configuration from settings itself.
            self.price_model = CommodityPriceModel()
            logger.info(f"Price information model initialized (live data: {use_live_price})")
        except Exception as e:
            logger.error(f"Error initializing price model: {str(e)}")
            self.price_model = None
        
        # Initialize weather model
        try:
            # Weather model now gets configuration from environment variables
            self.weather_model = WeatherModel()
            logger.info("Weather model initialized")
        except Exception as e:
            logger.error(f"Error initializing weather model: {str(e)}")
            self.weather_model = None
        
        # Initialize disease model
        try:
            self.disease_model = DiseaseModel()
            logger.info("Disease model initialized")
        except Exception as e:
            logger.error(f"Error initializing disease model: {str(e)}")
            self.disease_model = None
        
        logger.info("FarmChatbot initialized")
    
    def feature_health(self) -> Dict[str, Any]:
        """Report which chat capabilities are actually usable (spec §6).

        Never raises: health information must not take the API down.
        """
        def usable(model) -> bool:
            try:
                return bool(model)
            except Exception:  # noqa: BLE001
                return False

        deepseek = getattr(self, "deepseek_model", None)

        def llm_usable(model) -> bool:
            # The client object exists even without an API key; only an
            # actually configured provider can answer.
            return usable(model) and bool(getattr(model, "available", True))

        return {
            "faq": usable(getattr(self, "faq_model", None)),
            "crop": usable(getattr(self, "crop_model", None)),
            "disease": usable(getattr(self, "disease_model", None)),
            "llm": llm_usable(deepseek),
        }

    def _detect_intent(self, query):
        """
        Detect the user's intent from the query.
        
        Args:
            query (str): User query
        
        Returns:
            str: Detected intent (faq, crop, price, weather, disease, scheme,
                greeting, unknown)
        """
        query_lower = query.lower()
        
        # Greetings in English and in the languages the chat UI offers as
        # quick replies; the patterns below are matched case-insensitively.
        greeting_patterns = [
            r'\bhello\b', r'\bhi\b', r'\bhey\b', r'\bgreetings\b', 
            r'\bwhat\'?s up\b', r'\bhow are you\b', r'\bhow are things\b',
            r'\bnamaste\b', r'\bnamaskar\b',
            r'\bgood morning\b', r'\bgood afternoon\b', r'\bgood evening\b',
            r'नमस्ते', r'नमस्कार', r'ಹಲೋ', r'ನಮಸ್ಕಾರ', r'నమస్తే', r'வணக்கம்',
        ]
        for pattern in greeting_patterns:
            if re.search(pattern, query_lower):
                return 'greeting'

        # Government-scheme / eligibility questions. This covers the "Am I
        # eligible for ...?" prefill the schemes page sends, in each UI
        # language, before generic words like "crop" can claim the query.
        # Follow-up words (documents/apply/benefits) only count as scheme
        # questions when a scheme is already in play (see process_query).
        scheme_patterns = [
            r'\beligib', r'\bschemes?\b', r'\bsubsid',
            r'\bgovernment (?:scheme|grant|support|help)\b',
            r'योजना', r'पात्र', r'सब्सिडी', r'अनुदान',
            r'ಯೋಜನೆ', r'ಅರ್ಹ', r'ಸಬ್ಸಿಡಿ',
            r'పథక', r'అర్హ', r'సబ్సిడీ',
            r'திட்ட', r'தகுதி', r'மானிய',
            r'\bdocuments?\b', r'\bapply\b', r'\bapplication\b',
            r'\bbenefits?\b',
            # Loans and credit: "KCC interest rate" is a scheme question, not a
            # mandi price question, even though it says "rate".
            r'\bkcc\b', r'\bkisan credit\b', r'\bcredit card\b',
            r'\bloans?\b', r'\binterest rate\b', r'\binterest\b',
            r'ऋण', r'कर्ज', r'साख', r'ಸಾಲ', r'ರుణ', r'రుణం', r'கடன்',
            # "Which documents?" chip in the five scripts.
            r'दस्तावेज', r'दस्तऐवज', r'कागदपत्र', r'ದಾಖಲೆ', r'పత్రాల', r'ஆவண',
        ]
        for pattern in scheme_patterns:
            if re.search(pattern, query_lower):
                return 'scheme'

        # Price / mandi queries. Indic entries are matched as plain substrings
        # because word boundaries do not apply to these scripts.
        price_patterns = [
            r'\bprice\b', r'\bcost\b', r'\bmarket\b', r'\bsell\b',
            r'\brate\b', r'\bvalue\b', r'\bexpense\b', r'\bworth\b',
            r'\bhow much is\b', r'\bhow much are\b', r'\btrading at\b',
            r'\bcurrent price\b', r'\bmarket price\b',
            # Hinglish, the way most farmers type it.
            r'\bbha+v\b', r'\bda+a+m\b', r'\bke?emat\b', r'\bkimat\b',
            r'\bmandi\b', r'\bbech\w*\b', r'\bbik\w*\b',
            # "रेट" is the word Hindi and Marathi speakers use most often.
            r'भाव', r'कीमत', r'दाम', r'बाजार', r'रेट', r'दर',
            r'ಬೆಲೆ', r'ದರ', r'ధర', r'விலை',
        ]
        for pattern in price_patterns:
            if re.search(pattern, query_lower):
                return 'price'

        # Weather queries, including the localized quick replies.
        weather_patterns = [
            r'\bweather\b', r'\btemperature\b', r'\brain\b', r'\bforecast\b',
            r'\bhumidity\b', r'\bclimatic\b', r'\bprecipitation\b',
            r'\bhumid\b', r'\bhot\b', r'\bcold\b', r'\bcloudy\b',
            r'\bsunny\b', r'\bstorm\b', r'\bthunder\b', r'\bwind\b',
            r'\bclimate\b', r'\bmeteorological\b',
            r'\bmausam\b', r'\bbarish\b', r'\bbaarish\b', r'\bgarmi\b', r'\bsardi\b',
            r'मौसम', r'बारिश', r'वर्षा', r'तापमान', r'हवामान', r'पाऊस',
            r'ಹವಾಮಾನ', r'ಮಳೆ', r'ತಾಪಮಾನ', r'వాతావరణం', r'వర్షం', r'వాన',
            r'வானிலை', r'மழை', r'வெப்பநிலை',
        ]
        for pattern in weather_patterns:
            if re.search(pattern, query_lower):
                return 'weather'

        # Disease / pest queries, including the localized quick replies.
        disease_patterns = [
            r'\bdisease\b', r'\bpest\b', r'\binfect\b', r'\bsymptom\b',
            r'\bspots\b', r'\blesion\b', r'\bwilt\b', r'\brust\b',
            r'\bmildew\b', r'\brot\b', r'\bblight\b', r'\binsect\b',
            r'\bbug\b', r'\baphid\b', r'\bbeetle\b', r'\bcaterpillar\b',
            r'\bmoth\b', r'\bworm\b', r'\bmosaic\b', r'\byellow\b',
            r'\btreat\b', r'\bcure\b', r'\bcontrol\b', r'\bprevent\b',
            r'\bmanagement\b', r'\bprotection\b',
            r'\brog\w*\b', r'\bbimari\b', r'\bbeemari\b', r'\bilaaj\b',
            r'\bkeeda\b', r'\bkida\b', r'\bkide\b', r'\bdawa\w*\b',
            r'रोग', r'बीमारी', r'कीट', r'कीड', r'ರೋಗ', r'ಕೀಟ',
            r'వ్యాధి', r'పురుగు', r'நோய்', r'பூச்சி',
        ]
        for pattern in disease_patterns:
            if re.search(pattern, query_lower):
                return 'disease'

        # Crop recommendations. The UI's "What crops to grow?" chip and its
        # localized equivalents must land here, while general soil-health
        # questions stay conversational (no invented NPK values).
        crop_patterns = [
            r'\bcrop recommendation\b', r'\bwhat crop\b', r'\bwhich crop\b',
            r'\bsuitable crop\b', r'\bplant in\b', r'\bgrow in\b',
            r'\bcrops should i plant\b', r'\bwhat to plant\b', r'\bplanting\b',
            r'\bwhat crops?\b',
            r'\bcrops?\b.*\b(?:grow|plant|sow)\b',
            r'\b(?:grow|plant|sow)\b.*\bcrops?\b',
            r'\bwhat to grow\b',
            r'\bfasal\b', r'\bboai\b', r'\bboina\b', r'\bbaani\b',
            r'फसल', r'उगाएं', r'बोएं', r'बीज', r'पीक', r'ಬೆಳೆ', r'పంట', r'பயிர்',
        ]
        for pattern in crop_patterns:
            if re.search(pattern, query_lower):
                return 'crop'

        # A query that states its own soil test values is a crop query even
        # without the word "crop".
        if re.search(r'\bNPK\b', query, re.IGNORECASE) or re.search(r'\bpH\s*[=:]?\s*\d', query, re.IGNORECASE):
            return 'crop'

        # Default to unknown intent
        return 'unknown'
    
    def _get_greeting_response(self):
        """Generate a greeting response."""
        greetings = [
            "Hello! I'm your farming assistant. How can I help you today?",
            "Hi there! Ask me anything about farming, crops, weather, or market prices.",
            "Greetings! I'm here to help with your agricultural queries.",
            "Welcome! How can I assist you with your farming needs today?"
        ]
        
        import random
        return self._get_base_response(
            response_text=random.choice(greetings),
            intent='greeting',
            confidence=1.0,
            source='static'
        )

    def _get_scheme_information(
        self, query: str, state: Optional[str] = None,
        fallback_matches: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Answer scheme/eligibility questions from the shared catalog.

        Only the scheme's published criterion is quoted; the bot never decides
        whether a farmer qualifies.
        """
        closing = (
            "Only the implementing agency can confirm your application; "
            "check the official portal for the current rules."
        )
        matches = find_schemes_in_query(query)
        if not matches and fallback_matches:
            matches = fallback_matches

        if not matches:
            listed = "\n".join(
                f"- {scheme['scheme_name']}: {scheme['amount']}" for scheme in SCHEMES
            )
            return {
                "response_text": (
                    "FarmGenius lists these national schemes:\n"
                    f"{listed}\n\nWhich one would you like to check? "
                    "I can quote each scheme's published eligibility. " + closing
                ),
                "confidence": 0.5,
                "source": "scheme_catalog",
                "intent": "scheme",
                "found": True,
            }

        parts = [
            (
                f"{scheme['scheme_name']} ({scheme['category']}) — {scheme['amount']}.\n"
                f"Published eligibility: {scheme['eligibility']}.\n"
                f"Official details: {scheme['link']}"
            )
            for scheme in matches
        ]
        if state and state.strip():
            parts.append(
                f"State-specific rules and additional schemes: "
                f"https://www.myscheme.gov.in/search?state={state.strip()}"
            )
        return {
            "response_text": "\n\n".join(parts) + "\n\n" + closing,
            "confidence": 0.8,
            "source": "scheme_catalog",
            "intent": "scheme",
            "found": True,
        }

    def _get_base_response(self, response_text: str, intent: str, confidence: float, source: str, additional_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Create a base response dictionary.
        
        Args:
            response_text (str): Text response
            intent (str): Detected intent
            confidence (float): Confidence score
            source (str): Source of the response
            additional_data (dict, optional): Additional data for the response
            
        Returns:
            dict: Response data
        """
        # Generate a response ID - in real implementation, this would likely be a UUID
        import random
        response_id = str(random.randint(1000, 9999))
        
        # Create the response data structure
        response_data = {
            "response_text": response_text,
            "confidence": confidence,
            "source": source,
            "intent": intent,
            "response_id": response_id,
            "timestamp": datetime.now().isoformat(),
            "found": True  # Add default found attribute to all responses
        }
        
        # Add any additional data
        if additional_data:
            response_data.update(additional_data)
            
        return response_data
    
    def _extract_commodity_info(self, query):
        """
        Extract commodity information from a query.
        
        Args:
            query (str): User query
        
        Returns:
            dict: Extracted commodity information
        """
        commodity_info = {}

        # The price service knows every crop it can quote: English, Hinglish
        # ("chana", "gehu", "sarson") and the five farmer scripts. Ask it first
        # so a farmer's own words reach the real data instead of the model.
        commodity = None
        price_model = getattr(self, 'price_model', None)
        if price_model:
            try:
                commodity = price_model.find_commodity(query)
            except Exception:  # noqa: BLE001 - matching is best-effort
                logger.debug("Commodity match failed", exc_info=True)

        # Fallback list for callers without a price model (tests, health checks).
        if not commodity:
            commodities = [
                'wheat', 'rice', 'corn', 'soybeans', 'cotton',
                'sugarcane', 'coffee', 'tea', 'potatoes', 'tomatoes'
            ]
            # The UI's quick replies are localized, so add the English commodity
            # words for any native-script crop name before scanning.
            scan_query = english_crop_names(query).lower()
            for name in commodities:
                stem = name[:-2] if name.endswith('es') else name.rstrip('s')
                if re.search(r'\b' + re.escape(stem) + r's?\b', scan_query):
                    commodity = 'corn' if name == 'corn' else stem
                    break

        if commodity:
            commodity_info['commodity'] = commodity
            
            # Try to extract a date
            date_patterns = [
                r'on ([0-9]{4}-[0-9]{1,2}-[0-9]{1,2})',
                r'for ([0-9]{1,2}[/-][0-9]{1,2}[/-][0-9]{2,4})',
                r'at ([0-9]{1,2}[/-][0-9]{1,2}[/-][0-9]{2,4})',
                r'in ([A-Z][a-z]+ [0-9]{4})'
            ]
            
            for pattern in date_patterns:
                date_match = re.search(pattern, query)
                if date_match:
                    commodity_info['date'] = date_match.group(1)
                    break
            
            # Check if trend analysis is requested
            trend_patterns = [r'\btrend\b', r'\bchange\b', r'\bmovement\b', r'\bfluctuation\b']
            commodity_info['include_trends'] = any(re.search(pattern, query.lower()) for pattern in trend_patterns)
        
        return commodity_info
    
    def _extract_soil_params(self, query):
        """
        Extract soil parameters from a query.
        
        Args:
            query (str): User query
        
        Returns:
            dict: Extracted soil parameters
        """
        soil_params = {}
        
        # Extract NPK values
        npk_pattern = r'NPK.*?(\d+)[^\d]*(\d+)[^\d]*(\d+)'
        npk_match = re.search(npk_pattern, query)
        if npk_match:
            soil_params['N'] = int(npk_match.group(1))
            soil_params['P'] = int(npk_match.group(2))
            soil_params['K'] = int(npk_match.group(3))
        
        # Extract individual values if not already found
        if 'N' not in soil_params:
            n_pattern = r'[^a-zA-Z]N[^a-zA-Z]*?(\d+)'
            n_match = re.search(n_pattern, query)
            if n_match:
                soil_params['N'] = int(n_match.group(1))
        
        if 'P' not in soil_params:
            p_pattern = r'[^a-zA-Z]P[^a-zA-Z]*?(\d+)'
            p_match = re.search(p_pattern, query)
            if p_match:
                soil_params['P'] = int(p_match.group(1))
        
        if 'K' not in soil_params:
            k_pattern = r'[^a-zA-Z]K[^a-zA-Z]*?(\d+)'
            k_match = re.search(k_pattern, query)
            if k_match:
                soil_params['K'] = int(k_match.group(1))
        
        # Extract pH value
        ph_pattern = r'pH[^0-9]*([0-9]*\.?[0-9]+)'
        ph_match = re.search(ph_pattern, query)
        if ph_match:
            soil_params['ph'] = float(ph_match.group(1))
        
        return soil_params
    
    def _get_price_information(
        self, query, district: Optional[str] = None, state: Optional[str] = None,
        language: Optional[str] = None,
    ):
        """
        Get price information based on the query.
        
        Args:
            query (str): User query
        
        Returns:
            dict: Price information response
        """
        if not self.price_model:
            return {
                "response_text": "I'm sorry, the price information service is not available.",
                "confidence": 0.0,
                "source": "error",
                "intent": "price"
            }
        
        try:
            # Extract commodity information
            commodity_info = self._extract_commodity_info(query)
            
            if not commodity_info.get('commodity'):
                # The price question named no crop. Ask for it in the farmer's
                # own language and keep the answer local: a language model
                # cannot know today's mandi rate.
                code = (language or 'en').lower()[:2]
                return {
                    "response_text": ASK_CROP.get(code, ASK_CROP['en']),
                    "confidence": 0.4,
                    "source": "static",
                    "intent": "price",
                    "found": True,
                }
            
            # Get price data for the farmer's district when known; the model
            # widens to state/national live quotes when the local mandi has
            # not reported this commodity today.
            price_data = self.price_model.get_price(
                commodity_info['commodity'], district=district, state=state
            )

            if not price_data.get('available'):
                code = (language or 'en').lower()[:2]
                return {
                    "response_text": NO_PRICE.get(code, NO_PRICE['en']).format(
                        crop=str(commodity_info['commodity']).capitalize()
                    ),
                    "confidence": 0.3,
                    "source": "static",
                    "intent": "price",
                    "found": True,
                }

            estimated = bool(price_data.get('estimated'))
            if estimated:
                qualifier = "This is a reference estimate, not a live mandi quote."
            else:
                market = price_data.get('market') or 'a mandi'
                market_state = price_data.get('state')
                origin = f"{market}, {market_state}" if market_state else market
                if price_data.get('scope') == 'state':
                    qualifier = (
                        f"No live quote from your district today; the latest live "
                        f"quote is from {origin}."
                    )
                elif price_data.get('scope') == 'national':
                    qualifier = (
                        f"No live quote from your state today; the latest live "
                        f"quote is from {origin}."
                    )
                else:
                    qualifier = f"Live mandi quote from {origin}."
            # Farmers read and hear "9,250 rupees per quintal on 11 Dec 2026"
            # better than "9250.0 INR/quintal as of 2026-12-11".
            name = commodity_info['commodity'].capitalize()
            if self.price_model:
                try:
                    name = self.price_model.display_name(commodity_info['commodity'])
                except Exception:  # noqa: BLE001 - the name is cosmetic
                    logger.debug("Could not read the display name", exc_info=True)
            amount = self._spoken_amount(price_data.get('modal_price'))
            day = self._readable_date(price_data.get('date'))
            unit = str(price_data.get('unit') or 'INR/quintal')
            unit_text = "rupees per quintal" if unit == 'INR/quintal' else unit
            response_text = (
                f"The price of {name} is {amount} {unit_text} on {day}. {qualifier}"
            )

            return {
                "response_text": response_text,
                "confidence": 0.6 if estimated else 0.9,
                "source": "price_model",
                "intent": "price",
                "found": True,
                "price_data": price_data
            }
            
        except Exception as e:
            logger.error(f"Error getting price information: {str(e)}")
            return {
                "response_text": "I'm sorry, I couldn't retrieve the price information. Please try again.",
                "confidence": 0.0,
                "source": "error",
                "intent": "price"
            }
    
    @staticmethod
    def _spoken_amount(value) -> str:
        """A price a farmer can read aloud: 9250.0 -> 9,250."""
        try:
            return f"{float(value):,.0f}"
        except (TypeError, ValueError):
            return str(value or "")

    @staticmethod
    def _readable_date(value) -> str:
        """ISO date to the day-month form farmers use: 2026-12-11 -> 11 Dec 2026."""
        try:
            return datetime.strptime(str(value), '%Y-%m-%d').strftime('%d %b %Y')
        except (TypeError, ValueError):
            return str(value or '')

    def _get_crop_recommendation(self, query):
        """
        Get crop recommendations based on the query.
        
        Args:
            query (str): User query
        
        Returns:
            dict: Crop recommendation response
        """
        if not self.crop_model:
            return {
                "response_text": "I'm sorry, the crop recommendation service is not available.",
                "confidence": 0.0,
                "source": "error",
                "intent": "crop"
            }
        
        try:
            # Extract soil parameters
            soil_params = self._extract_soil_params(query)
            
            if not soil_params:
                # Never invent soil values: without a real soil test the model
                # would recommend a crop from made-up inputs.
                return {
                    "response_text": (
                        "To recommend a crop I need your soil test values: nitrogen (N), "
                        "phosphorus (P), potassium (K) and pH — for example "
                        "\"NPK 120 60 40, pH 6.8\". If you have not tested your soil, "
                        "your local KVK can help."
                    ),
                    "confidence": 0.3,
                    "source": "static",
                    "intent": "crop",
                    "found": True,
                }
            
            # Get recommendations
            recommendations = self.crop_model.predict(soil_params)
            
            if not recommendations.get('top_recommendations'):
                return {
                    "response_text": "Unable to generate crop recommendations for the provided soil parameters.",
                    "confidence": 0.3,
                    "source": "error",
                    "intent": "crop"
                }
            
            # Format response text
            top_crop = recommendations['top_recommendations'][0]
            crop_info = get_crop_description(top_crop['crop'])
            response_text = f"{top_crop['crop']} is recommended for your soil conditions with "
            response_text += f"{top_crop['confidence']:.1%} confidence. "
            response_text += f"Based on the soil values you gave (N {soil_params['N']}, "
            response_text += f"P {soil_params['P']}, K {soil_params['K']}, pH {soil_params['ph']}), "
            response_text += f"{top_crop['crop']} fits."
            ideal_soil = str(crop_info.get('ideal_soil') or '').strip().rstrip('.')
            if ideal_soil and not ideal_soil.lower().startswith('consult'):
                response_text += f" It grows best in {ideal_soil}."
            
            return {
                "response_text": response_text,
                "confidence": top_crop['confidence'],
                "source": "crop_model",
                "intent": "crop",
                "found": True,
                "recommendations": recommendations
            }
            
        except Exception as e:
            logger.error(f"Error getting crop recommendations: {str(e)}")
            return {
                "response_text": "I'm sorry, I couldn't generate crop recommendations. Please try again.",
                "confidence": 0.0,
                "source": "error",
                "intent": "crop"
            }
    
    def _get_weather_information(self, query, default_location: Optional[str] = None):
        """
        Get weather information based on the query.
        
        Args:
            query (str): User query
        
        Returns:
            dict: Weather information response
        """
        if not self.weather_model:
            return {
                "response_text": "I'm sorry, the weather information service is not available.",
                "confidence": 0.0,
                "source": "error",
                "intent": "weather"
            }
        
        try:
            # Extract location, falling back to the farmer's own district when
            # the question does not name a place ("Weather this week").
            location = self.weather_model._extract_location_from_query(
                query, default_location=default_location
            )
            
            if not location:
                return {
                    "response_text": "Please specify a location for weather information.",
                    "confidence": 0.3,
                    "source": "error",
                    "intent": "weather"
                }
            
            # Get weather data
            weather_data = self.weather_model.get_weather(location)
            current_weather = weather_data.get('current', {})
            
            if not current_weather:
                return {
                    "response_text": f"I'm sorry, I couldn't retrieve the weather information for {location}.",
                    "confidence": 0.3,
                    "source": "error",
                    "intent": "weather"
                }
            
            # Ensure location is set in current weather data
            current_weather['location'] = location
            
            # Format response text using the weather model's formatter
            response_text = self.weather_model.format_weather_response(current_weather)

            # A question about rain, tomorrow or the coming days needs the
            # outlook, not only the sky right now.
            if OUTLOOK_PATTERN.search(query):
                try:
                    outlook = self.weather_model.get_weather_forecast(location, days=3)
                    response_text = (
                        f"{response_text}\n\n"
                        + self.weather_model.format_forecast_response(
                            outlook['forecast_data'], days=3
                        )
                    )
                except Exception:  # noqa: BLE001 - current weather still helps
                    logger.warning("Could not read the weather outlook", exc_info=True)
            
            return {
                "response_text": response_text,
                "confidence": 0.9,
                "source": "weather_model",
                "intent": "weather",
                "found": True,
                "weather_data": weather_data
            }
            
        except Exception as e:
            logger.error(f"Error getting weather information: {str(e)}")
            return {
                "response_text": f"I'm sorry, I couldn't retrieve the weather information. Error: {str(e)}",
                "confidence": 0.0,
                "source": "error",
                "intent": "weather"
            }
    
    def _get_disease_information(self, query):
        """Get disease information from query by searching the disease database."""
        try:
            # Localized quick replies name the crop in local script; add the
            # English crop name so the English disease database can match it.
            query_lower = english_crop_names(query).lower()
            # Hinglish names ("tamatar", "pyaaz") missed the English database.
            price_model = getattr(self, 'price_model', None)
            if price_model:
                try:
                    canonical_crop = price_model.find_commodity(query)
                except Exception:  # noqa: BLE001 - lookup is best effort
                    canonical_crop = None
                if canonical_crop and canonical_crop not in query_lower:
                    query_lower = f"{query_lower} {canonical_crop}"
            
            # Check if query contains image-related keywords
            if any(word in query_lower for word in ['image', 'picture', 'photo', 'upload']):
                return {
                    'found': True,
                    'response_text': 'Please use the Disease Detection page to upload an image for accurate disease identification.',
                    'intent': 'disease',
                    'confidence': 0.8,
                    'source': 'disease_model'
                }
            
            # Search the disease database for matching diseases
            matched_diseases = []
            query_words = set(query_lower.split())
            
            for disease_name, disease_info in self.disease_model.disease_db.items():
                name_lower = disease_name.lower()
                crop_name = disease_info.get('crop', '').lower()
                disease_words = set(name_lower.split())
                
                # Score-based matching
                score = 0
                
                # High score: crop name matches
                if crop_name and crop_name in query_lower:
                    score += 3
                
                # High score: disease type keyword matches (e.g., "blight", "rust", "mosaic")
                disease_type_words = disease_words - {crop_name}  # Words that aren't the crop name
                for w in disease_type_words:
                    if w in query_lower and len(w) > 3:
                        score += 3
                
                # Medium score: disease name words appear in query
                common_words = query_words & disease_words
                significant_common = {w for w in common_words if len(w) > 3}
                score += len(significant_common)
                
                if score >= 3:
                    matched_diseases.append((score, disease_name, disease_info))
            
            # Sort by score descending and take top 5
            matched_diseases.sort(key=lambda x: x[0], reverse=True)
            matched_diseases = [(name, info) for _, name, info in matched_diseases[:5]]
            
            if matched_diseases:
                response_parts = []
                for disease_name, disease_info in matched_diseases:
                    # Skip 'healthy' entries
                    if 'healthy' in disease_name.lower():
                        continue
                    part = f"**{disease_name}** ({disease_info.get('type', 'Unknown type')})\n"
                    part += f"Crop: {disease_info.get('crop', 'Unknown')}\n"
                    symptoms = disease_info.get('symptoms', [])
                    if symptoms:
                        part += f"Symptoms: {', '.join(symptoms)}\n"
                    treatments = disease_info.get('treatment', [])
                    if treatments:
                        part += f"Treatment: {', '.join(treatments)}"
                    response_parts.append(part)
                
                if response_parts:
                    response_text = "Here's what I found about plant diseases related to your query:\n\n"
                    response_text += "\n\n".join(response_parts)
                    response_text += "\n\nFor more accurate identification, you can upload an image on the Disease Detection page."
                    
                    return {
                        'found': True,
                        'response_text': response_text,
                        'intent': 'disease',
                        'confidence': 0.85,
                        'source': 'disease_model'
                    }
            
            # If no matches found, provide general guidance with available crops
            try:
                available_crops = sorted(set(name.split()[0] for name in self.disease_model.class_names))
            except Exception:
                available_crops = []
            
            response_text = "I couldn't find a specific disease matching your query. "
            if available_crops:
                response_text += f"The system supports disease detection for: {', '.join(available_crops)}. "
            response_text += "For accurate identification, please upload a clear image of the affected plant on the Disease Detection page."
            
            return {
                'found': True,
                'response_text': response_text,
                'intent': 'disease',
                'confidence': 0.6,
                'source': 'disease_model'
            }
            
        except Exception as e:
            logger.error(f"Error getting disease information: {str(e)}")
            return {
                'found': False,
                'response_text': 'Error processing disease query. Please try again.',
                'intent': 'disease',
                'confidence': 0.0,
                'source': 'error'
            }

    def identify_disease(self, description: str, user_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Identify disease based on description.
        
        Args:
            description (str): Disease description
            user_id (str, optional): User identifier
            
        Returns:
            Dict[str, Any]: Disease identification results
        """
        try:
            # For text queries, provide guidance to use image upload
            response = {
                'response_id': str(uuid.uuid4()),
                'response_text': (
                    "For accurate disease identification, please upload a clear image of the affected plant part. "
                    "The system uses advanced image recognition to detect diseases in: "
                    f"{', '.join(sorted(set(name.split()[0] for name in self.disease_model.class_names)))}"
                ),
                'found': True,
                'disease_info': None,
                'alternatives': None,
                'timestamp': datetime.now().isoformat()
            }
            
            # Save to conversation history if user_id provided
            if user_id:
                self._save_to_history(user_id, description, response)
            
            return response
            
        except Exception as e:
            logger.error(f"Error in disease identification: {str(e)}")
            raise Exception(f"Error identifying disease: {str(e)}")
    
    def process_query(
        self,
        query: str,
        user_id: Optional[str] = None,
        target_lang: Optional[str] = None,
        district: Optional[str] = None,
        state: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Process a user query and return a response.

        Args:
            query (str): User's query
            user_id (str, optional): User identifier
            target_lang (str, optional): Target language code
            history (list, optional): Earlier turns from this chat, oldest
                first, as ``{"role": "user"|"bot", "text": ...}``.

        Returns:
            dict: Response data
        """
        try:
            # Preferences are owned by the HTTP layer; the chatbot stays stateless.
            preferences = {}

            # Detect intent
            intent = self._detect_intent(query)

            default_location = f"{district}, {state}, India" if district and state else None
            
            # First try to get a response from specialized models
            response = None
            
            # Process based on intent
            if intent == 'greeting':
                response = self._get_greeting_response()
            elif intent == 'faq':
                faq_response = (
                    self.faq_model.get_answer(query, threshold=FAQ_MATCH_THRESHOLD)
                    if self.faq_model else {"results": []}
                )
                # A weak embedding match must not answer a different question.
                response = (
                    self._format_faq_response(faq_response, query)
                    if self._faq_answer_fits(query, faq_response) else None
                )
            elif intent == 'price':
                price_query = query
                if not self._extract_commodity_info(query).get('commodity'):
                    # "When to sell?" or "Crop price" names no crop. The crop
                    # from the last turn is the one the farmer means.
                    for turn in reversed(history or []):
                        past = str((turn or {}).get('text') or '')
                        if past and self._extract_commodity_info(past).get('commodity'):
                            price_query = f"{past} {query}"
                            break
                response = self._get_price_information(
                    price_query, district=district, state=state, language=target_lang
                )
            elif intent == 'crop':
                response = self._get_crop_recommendation(query)
            elif intent == 'weather':
                response = self._get_weather_information(query, default_location=default_location)
            elif intent == 'disease':
                response = self._get_disease_information(query)
            elif intent == 'scheme':
                matches = find_schemes_in_query(query)
                user_key = user_id or 'anon'
                if not hasattr(self, '_last_scheme'):
                    self._last_scheme = {}
                if matches:
                    self._last_scheme[user_key] = matches
                else:
                    matches = self._last_scheme.get(user_key)
                response = self._get_scheme_information(
                    query, state=state, fallback_matches=matches
                )
            
            # If no response or error, try DeepSeek as fallback
            # Only use DeepSeek for FAQ intent or when specialized models return errors
            use_deepseek = False

            # Retrieval fallback: when no specialized intent matched, try the
            # embedding-based FAQ model before giving up to the LLM. This keeps
            # the curated FAQ reachable instead of relying on regex alone.
            if response is None and intent == 'unknown' and self.faq_model:
                try:
                    faq_response = self.faq_model.get_answer(query, threshold=FAQ_MATCH_THRESHOLD)
                    if faq_response.get('found_answer') and self._faq_answer_fits(query, faq_response):
                        response = self._format_faq_response(faq_response, query)
                except Exception:  # noqa: BLE001 - FAQ is best-effort
                    logger.debug("FAQ retrieval failed", exc_info=True)
            if not response:
                use_deepseek = True
            elif not response.get('found', False):
                use_deepseek = True
            elif response.get('source') == 'error':
                use_deepseek = True
            elif intent == 'faq' and self._should_use_deepseek(response):
                # Only apply the quality check to FAQ responses
                use_deepseek = True
            elif intent == 'disease' and self._wants_action_advice(query):
                # "What do I spray?" needs advice about action; the disease
                # record only describes symptoms.
                use_deepseek = True
            elif (
                intent == 'price'
                and response.get('found')
                and response.get('price_data')
                and _SELL_ADVICE.search(query)
            ):
                # "When should I sell?" needs today's verified price as a fact,
                # plus advice. The price is passed as grounding below.
                use_deepseek = True

            if use_deepseek and not self.deepseek_model:
                logger.info("LLM unavailable; keeping the local answer")
                use_deepseek = False

            if use_deepseek:
                # Keep the local answer: if the model's answer fails its checks
                # this is what the farmer gets instead.
                local_answer = response
                logger.info(f"Using DeepSeek model for response generation (intent={intent})")
                llm_context = {
                    'intent': intent,
                    'language': target_lang or 'en',
                    'preferences': preferences,
                    # The chat page sends the real turns; saved history is only
                    # a fallback for clients that do not send any.
                    'conversation': list(history or []),
                    'previous_responses': (
                        '' if history else self._get_recent_responses(query, user_id=user_id)
                    ),
                }
                if (
                    intent in {'disease', 'price', 'weather', 'crop'}
                    and (local_answer or {}).get('response_text')
                ):
                    # Our own record (disease entry, mandi quote, weather) is a
                    # fact the model must not contradict or Invent around.
                    llm_context['grounding'] = local_answer['response_text']
                llm_response = self.deepseek_model.generate_response(query, llm_context)
                if isinstance(llm_response, dict):
                    llm_response.setdefault('intent', intent)
                if isinstance(llm_response, dict) and llm_response.get('validated', True):
                    response = llm_response
                else:
                    # A rejected answer is never shown. A curated local answer
                    # beats nothing; otherwise say plainly that we don't know.
                    usable_local = (
                        local_answer
                        if (local_answer or {}).get('found') and (local_answer or {}).get('response_text')
                        else None
                    )
                    response = usable_local or self._no_verified_answer(target_lang)
            
            # Add found attribute if not present
            if 'found' not in response:
                response['found'] = True
            
            # Translate the response if needed. TRANSLATE_ENABLED=false keeps
            # answer text on this server; callers get the English answer.
            # Scheme answers are intentionally left untranslated: they carry
            # English scheme names, amounts and URLs that a machine translator
            # can mangle.
            if (
                get_settings().translate_enabled
                and self.language_model
                and target_lang
                and target_lang != 'en'
                and intent != 'scheme'
                # Skip the round trip when the answer is already in the
                # farmer's script; translating Hindi to Hindi degrades it.
                and native_share(str(response.get('response_text') or ''), target_lang)
                < MIN_NATIVE_SHARE
            ):
                if response.get('response_text'):
                    translated_text = self.language_model.translate(response['response_text'], target_lang)
                    response['response_text'] = translated_text
                    response['language'] = target_lang
            
            # A model answer must read in the language the farmer asked for.
            # This runs after translation, so it is the first point where the
            # text can be judged against the UI language — including English,
            # which the model sometimes abandons partway through an answer.
            if (
                response.get('source') == 'deepseek_api'
                and response.get('response_text')
            ):
                language_check = validate_answer(
                    response['response_text'], target_lang or 'en'
                )
                if language_check.ok:
                    response['response_text'] = language_check.text
                else:
                    logger.warning(
                        "Translated answer failed its checks (%s); using the KVK reply",
                        ",".join(language_check.reasons) or "unknown",
                    )
                    response = self._no_verified_answer(target_lang)

            # Last safety net: no source may serve an answer dated to an old
            # year. A curated FAQ row can carry an old price just like a model
            # answer can, and a farmer would act on it.
            if has_stale_data(str(response.get('response_text') or '')):
                logger.warning(
                    "Dropping a stale-dated answer (source=%s)", response.get('source')
                )
                response = self._no_verified_answer(target_lang)

            # LLM answers carry their own validation flag; everything else is
            # curated data or retrieved text.
            if 'validated' not in response:
                response['validated'] = response.get('source') != 'deepseek_api'

            # Promotion into the FAQ corpus happens offline in a batch job; the
            # request path only records what was served.
            try:
                log_answer(
                    query=query,
                    answer=str(response.get('response_text') or ''),
                    language=target_lang or 'en',
                    intent=str(response.get('intent') or intent),
                    source=str(response.get('source') or ''),
                    validated=bool(response.get('validated')),
                    truncated=bool(response.get('truncated')),
                    user_id=user_id,
                )
            except Exception:  # noqa: BLE001 - logging must never break a reply
                logger.debug("Could not record the chat answer", exc_info=True)

            # In-memory context only. Durable history is written by the API layer.
            if user_id:
                self._save_to_history(user_id, query, response)

            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            error_response = {
                "response_text": "I'm sorry, but I encountered an error processing your request.",
                "confidence": 0.0,
                "source": "error",
                "intent": "error",
                "found": False,
                "error": str(e)
            }
            return error_response
        
    def _wants_action_advice(self, query: str) -> bool:
        """True when the farmer is asking what to do, not what a disease is."""
        return bool(_ACTION_ADVICE.search(query or ''))

    def _no_verified_answer(self, language: Optional[str] = None) -> Dict[str, Any]:
        """The honest reply when neither local data nor a checked LLM answer exists."""
        code = (language or 'en').lower()[:2]
        return {
            'response_text': NO_ANSWER.get(code, NO_ANSWER['en']),
            'confidence': 0.0,
            'source': 'static',
            'intent': 'unknown',
            'found': True,
            'validated': True,
        }

    def offline_pack(self, limit: int = 300) -> Dict[str, Any]:
        """Curated question/answer pairs the client can cache for offline use.

        This is the same text tier 1 serves online, so an offline answer is
        never a different (model-generated) claim.
        """
        faq: List[Dict[str, str]] = []
        try:
            data = getattr(self.faq_model, 'faq_data', None)
            if data is not None:
                for _, row in data.head(limit).iterrows():
                    question = str(row.get('question') or '').strip()
                    answer = str(row.get('answers') or '').strip()
                    if question and answer:
                        faq.append({'q': question, 'a': answer})
        except Exception:  # noqa: BLE001 - the pack is best effort
            logger.debug("Could not build the offline FAQ pack", exc_info=True)

        schemes = [
            {
                'name': scheme['scheme_name'],
                'category': scheme['category'],
                'amount': scheme['amount'],
                'eligibility': scheme['eligibility'],
                'link': scheme['link'],
            }
            for scheme in SCHEMES
        ]
        return {
            'faq': faq,
            'schemes': schemes,
            'version': datetime.now().strftime('%Y-%m-%d'),
        }

    def _get_personalized_response(self, query: str, intent: str, preferences: Dict) -> Dict[str, Any]:
        """
        Get a personalized response based on user preferences and intent.
        
        Args:
            query (str): User's query
            intent (str): Identified intent
            preferences (dict): User preferences
            
        Returns:
            dict: Personalized response data
        """
        # Get response based on intent
        if intent == 'greeting':
            response_data = self._get_greeting_response()
        elif intent == 'price':
            response_data = self._get_price_information(query)
        elif intent == 'crop':
            response_data = self._get_crop_recommendation(query)
        elif intent == 'weather':
            response_data = self._get_weather_information(query)
        elif intent == 'disease':
            response_data = self._get_disease_information(query)
        else:
            # Try FAQ model for unknown intents
            if self.faq_model:
                faq_response = self.faq_model.get_answer(query)
                if faq_response['found']:
                    response_data = {
                        "response_text": faq_response['answer'],
                        "confidence": faq_response['confidence'],
                        "source": "faq_model",
                        "intent": intent
                    }
                else:
                    response_data = self._get_base_response(
                        "I'm not sure about that. Could you please rephrase your question?",
                        intent,
                        0.3,
                        'static'
                    )
            else:
                response_data = self._get_base_response(
                    "I'm not sure about that. Could you please rephrase your question?",
                    intent,
                    0.3,
                    'static'
                )
        
        # Add personalization based on preferences
        if preferences:
            # Add region-specific information if available
            if 'region' in preferences and preferences['region'] != 'unknown':
                response_data['region'] = preferences['region']
                
            # Add crop-specific information if user has preferred crops
            if 'crops' in preferences and preferences['crops']:
                response_data['user_crops'] = preferences['crops']
                
            # Add language preference
            if 'language' in preferences:
                response_data['language'] = preferences['language']
                
            # Add notification preferences
            if 'notifications_enabled' in preferences:
                response_data['notifications_enabled'] = preferences['notifications_enabled']
                
        return response_data
        
    def get_crop_recommendation(self, soil_params: Dict[str, float], user_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get personalized crop recommendations.
        
        Args:
            soil_params (dict): Soil parameters
            user_id (str, optional): User identifier
            
        Returns:
            dict: Recommendation data
        """
        # Get base recommendations
        if not self.crop_model:
            return {
                "response_text": "I'm sorry, the crop recommendation service is not available.",
                "confidence": 0.0,
                "source": "error",
                "intent": "crop",
                "found": False
            }
        recommendations = self.crop_model.predict(soil_params)
        return recommendations
        
    def get_price_info(self, commodity: str, user_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get personalized price information.
        
        Args:
            commodity (str): Commodity name
            user_id (str, optional): User identifier
            
        Returns:
            dict: Price information
        """
        # Get base price information
        if not self.price_model:
            return {
                "response_text": "I'm sorry, the price information service is not available.",
                "confidence": 0.0,
                "source": "error",
                "intent": "price",
                "found": False
            }
        price_data = self.price_model.get_price(commodity)
        return price_data
        
    def get_weather_info(self, location: str, user_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get personalized weather information.
        
        Args:
            location (str): Location name
            user_id (str, optional): User identifier
            
        Returns:
            dict: Weather information
        """
        # Get base weather information
        if not self.weather_model:
            return {
                "response_text": "I'm sorry, the weather information service is not available.",
                "confidence": 0.0,
                "source": "error",
                "intent": "weather",
                "found": False
            }
        weather_data = self.weather_model.get_weather(location)
        return weather_data
        
    def _save_to_history(self, user_id, query, response):
        """
        Save a query and its response to the conversation history.
        
        Args:
            user_id (str): User identifier
            query (str): User's query
            response (dict): Response data
        """
        # Initialize user's conversation history if not exists
        if user_id not in self.conversation_history:
            self.conversation_history[user_id] = []
            
        # Create a history entry
        history_entry = {
            'query': query,
            'response': response,
            'timestamp': datetime.now().isoformat()
        }
        
        # Add to conversation history
        self.conversation_history[user_id].append(history_entry)
        
        # Limit history size (optional)
        max_history = 100
        if len(self.conversation_history[user_id]) > max_history:
            self.conversation_history[user_id] = self.conversation_history[user_id][-max_history:]
            
        logger.debug(f"Added entry to conversation history for user {user_id}")

    def get_conversation_history(self, user_id, max_entries=10):
        """
        Get conversation history for a user.
        
        Args:
            user_id (str): User identifier
            max_entries (int, optional): Maximum number of entries to return
            
        Returns:
            dict: Conversation history
        """
        try:
            entries = self.conversation_history.get(user_id) or []
            if not entries:
                return {
                    "user_id": user_id,
                    "history": [],
                    "found": False,
                    "message": "No history found for this user"
                }

            # Get most recent entries
            history = entries[-max_entries:]
            
            return {
                "user_id": user_id,
                "history": history,
                "count": len(history),
                "found": True,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error getting conversation history: {str(e)}")
            return {
                "user_id": user_id,
                "history": [],
                "found": False,
                "error": str(e)
            }
    
    def get_available_commodities(self):
        """
        Get a list of available commodities.
        
        Returns:
            list: List of commodity names
        """
        if self.price_model:
            return [item["name"] for item in self.price_model.commodities()]
        return []

    #: Words that prove nothing about a FAQ match ("how to make biryani" and
    #: "how to make compost" share only "make").
    _FAQ_STOPWORDS = {
        "what", "which", "when", "where", "with", "this", "that", "these",
        "those", "have", "does", "will", "should", "would", "could", "about",
        "from", "your", "yours", "best", "good", "better", "help", "make",
        "making", "tell", "give", "there", "their", "them", "they", "some",
        "more", "most", "very", "into", "know", "need", "want", "like",
        "just", "also", "than", "then", "time", "many", "much", "does",
    }

    def _faq_answer_fits(self, query: str, faq_response: dict) -> bool:
        """True when a curated FAQ match shares a real word with the question."""
        results = (faq_response or {}).get("results") or []
        if not results:
            return False
        asked = {
            word
            for word in re.findall(r"[a-z]{4,}", str(query or "").lower())
            if word not in self._FAQ_STOPWORDS
        }
        if not asked:
            return False
        for item in results:
            matched = set(re.findall(r"[a-z]{4,}", str(item.get("question") or "").lower()))
            if asked & (matched - self._FAQ_STOPWORDS):
                return True
        return False

    def _format_faq_response(self, faq_response, query):
        """
        Format the response from the FAQ model.
        
        Args:
            faq_response (dict): Response from the FAQ model
            query (str): User query
            
        Returns:
            dict: Formatted response
        """
        if faq_response and faq_response.get('found_answer', False):
            # Get the top result
            top_result = faq_response['results'][0]
            
            return {
                "response_text": top_result['answer'],
                "confidence": top_result['score'],
                "intent": "faq",
                "source": "faq_model"
            }
        else:
            # No answer found
            return {
                "response_text": "I'm sorry, I don't have information on that topic. Could you try rephrasing your question?",
                "confidence": 0.0,
                "intent": "unknown",
                "source": "fallback"
            }

    def get_supported_languages(self) -> Dict[str, str]:
        """
        Get list of supported languages.
        
        Returns:
            dict: Dictionary of language codes and names
        """
        if self.language_model:
            return self.language_model.get_supported_languages()
        return {'en': 'English'}

    def process_voice_query(self, audio_file: str, user_id: Optional[str] = None, language: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a voice query from the user.
        
        Args:
            audio_file (str): Path to the audio file
            user_id (str, optional): User identifier
            language (str, optional): Language code for speech recognition
            
        Returns:
            dict: Response data including audio file path
        """
        try:
            if not self.voice_model:
                return {
                    "success": False,
                    "error": "Voice processing is not available"
                }
            
            # Convert speech to text
            success, text = self.voice_model.speech_to_text(audio_file, language or 'en')
            if not success:
                return {
                    "success": False,
                    "error": text
                }
            
            # Process the text query
            response_data = self.process_query(text, user_id, language)
            
            # Convert response to speech
            audio_response = self.voice_model.text_to_speech(
                response_data['response_text'],
                language or 'en'
            )
            
            if not audio_response:
                return {
                    "success": False,
                    "error": "Failed to generate audio response"
                }
            
            # Add audio file path to response
            response_data['audio_response'] = audio_response
            
            return response_data
            
        except Exception as e:
            logger.error(f"Error processing voice query: {str(e)}")
            return {
                "success": False,
                "error": f"Error processing voice query: {str(e)}"
            }
            
    def cleanup_voice_files(self, audio_files: List[str]) -> bool:
        """
        Clean up voice-related temporary files.
        
        Args:
            audio_files (List[str]): List of audio file paths to clean up
            
        Returns:
            bool: True if successful, False otherwise
        """
        if not self.voice_model:
            return False
            
        success = True
        for audio_file in audio_files:
            if not self.voice_model.cleanup_audio_file(audio_file):
                success = False
                logger.error(f"Failed to clean up audio file: {audio_file}")
                
        return success

    def _should_use_deepseek(self, response_data: Dict[str, Any]) -> bool:
        """
        Determine if DeepSeek should be used as a fallback.
        
        Args:
            response_data (Dict[str, Any]): Response from local model
            
        Returns:
            bool: True if DeepSeek should be used
        """
        if not self.deepseek_model:
            return False
            
        # Check confidence score
        if response_data.get('confidence', 0) < 0.7:  # Increased threshold
            logger.info(f"Using DeepSeek due to low confidence: {response_data.get('confidence', 0):.2f}")
            return True
            
        # Check if response is too generic
        response_text = response_data.get('response_text', '').lower()
        generic_phrases = [
            "i'm sorry, i don't understand",
            "could you please rephrase",
            "i'm not sure about that",
            "i don't have information on that",
            "please provide more details",
            "i need more information",
            "that's not clear",
            "i'm not certain",
            "i don't know",
            "i can't help with that"
        ]
        
        if any(phrase in response_text for phrase in generic_phrases):
            logger.info("Using DeepSeek due to generic response")
            return True
            
        # Check response quality
        if len(response_text.split()) < 20:  # Too short
            logger.info("Using DeepSeek due to short response")
            return True
            
        # Check for technical terms
        technical_terms = [
            'temperature', 'humidity', 'ph', 'nutrients', 'organic',
            'sustainable', 'climate', 'season', 'rotation', 'irrigation',
            'fertilizer', 'pest', 'disease', 'harvest', 'soil'
        ]
        
        if not any(term in response_text for term in technical_terms):
            logger.info("Using DeepSeek due to lack of technical terms")
            return True
            
        return False

    def _get_deepseek_response(self, query: str, intent: str, preferences: Dict[str, Any], user_id: str = None) -> Dict[str, Any]:
        """
        Get response from DeepSeek API.
        
        Args:
            query (str): User's query
            intent (str): Detected intent
            preferences (Dict[str, Any]): User preferences
            
        Returns:
            Dict[str, Any]: Response data
        """
        if not self.deepseek_model:
            return {
                "response_text": "I'm sorry, advanced AI assistance is not available at the moment.",
                "confidence": 0.0,
                "source": "error",
                "intent": intent,
                "found": False
            }
            
        # Prepare context for DeepSeek
        context = {
            "intent": intent,
            "user_preferences": preferences,
            "previous_responses": self._get_recent_responses(query, user_id=user_id)
        }
        
        try:
            # Get response from DeepSeek
            response = self.deepseek_model.generate_response(query, context)
            
            # Analyze response quality
            if response.get('success', False):
                quality_score = self.deepseek_model.analyze_response_quality(response)
                
                # Format the response in the expected structure
                formatted_response = {
                    "response_text": response.get('text', 'I apologize, but I could not generate a proper response.'),
                    "confidence": quality_score,
                    "source": "deepseek_model",
                    "intent": intent,
                    "found": True,
                    "quality_score": quality_score
                }
                
                return formatted_response
            else:
                # If DeepSeek failed, return an error
                return {
                    "response_text": "I apologize, but I could not process your request properly.",
                    "confidence": 0.0,
                    "source": "error",
                    "intent": intent,
                    "found": False,
                    "error": response.get('error', 'Unknown error')
                }
        except Exception as e:
            logger.error(f"Error in DeepSeek response: {str(e)}")
            return {
                "response_text": "I apologize, but I encountered an error while processing your request.",
                "confidence": 0.0,
                "source": "error",
                "intent": intent,
                "found": False,
                "error": str(e)
            }

    def _get_recent_responses(self, current_query: str, max_responses: int = 3, user_id: str = None) -> str:
        """
        Get recent responses from conversation history.
        
        Args:
            current_query (str): Current query
            max_responses (int): Maximum number of responses to include
            user_id (str): User identifier to scope history to
            
        Returns:
            str: Formatted recent responses
        """
        recent_responses = []
        if user_id and user_id in self.conversation_history:
            history = self.conversation_history[user_id]
            for entry in history[-max_responses:]:
                if entry['query'] != current_query:
                    recent_responses.append(f"Q: {entry['query']}\nA: {entry['response'].get('response_text', '')}")
        return "\n\n".join(recent_responses[-max_responses:])

    def _extract_location(self, query: str) -> str:
        """
        Extract location from query string.
        
        Args:
            query (str): Query string containing location
            
        Returns:
            str: Extracted location or default location
        """
        try:
            if hasattr(self, 'weather_model'):
                return self.weather_model._extract_location_from_query(query)
            return "New Delhi, India"  # Default location
        except Exception as e:
            logger.error(f"Error extracting location: {str(e)}")
            return "New Delhi, India"  # Default location on error


def main():
    """Test the chatbot with sample queries."""
    chatbot = FarmChatbot()
    
    test_queries = [
        "Hello, how are you?",
        "What is crop rotation?",
        "What crops should I plant in sandy soil with NPK 120-60-80 and pH 6.5?",
        "Recommend crops for soil with N 150, P 30, K 180",
        "What is the current price of wheat?",
        "How much does corn cost per bushel?",
        "Show me the price trend for rice over the past week",
        "What will the weather be like tomorrow?",
        "How can I prevent soil erosion?"
    ]
    
    for query in test_queries:
        response = chatbot.process_query(query)
        print(f"\nQuery: {query}")
        print(f"Intent: {response['intent']}")
        print(f"Response: {response['response_text']}")
        print(f"Confidence: {response['confidence']}")
        print(f"Source: {response['source']}")


if __name__ == "__main__":
    main() 