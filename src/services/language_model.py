import logging
import os
import re
import tempfile
import threading
from typing import Dict, List, Optional, Any
import json
from pathlib import Path

import requests

try:
    from deep_translator import GoogleTranslator
    HAS_TRANSLATOR = True
except Exception:
    HAS_TRANSLATOR = False

from langdetect import detect, detect_langs
from langdetect.lang_detect_exception import LangDetectException

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class LanguageModel:
    """
    Model to handle language detection and translation.
    """
    
    def __init__(self, data_dir: str = "data/languages"):
        """
        Initialize the language model.
        
        Args:
            data_dir (str): Directory to store language data
        """
        self.data_dir = Path(data_dir)
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            if not os.access(self.data_dir, os.W_OK):
                raise OSError("data directory is read-only")
        except OSError:
            # Serverless hosts mount the code directory read-only: keep the
            # translation cache in the writable temp directory instead.
            self.data_dir = Path(tempfile.gettempdir()) / "farmgenius_languages"
            self.data_dir.mkdir(parents=True, exist_ok=True)
        if HAS_TRANSLATOR:
            self.translator_available = True
        else:
            self.translator_available = False
            logger.warning("deep-translator not available – translation features disabled")
        #: Results are cached per target language and source text so repeated
        #: identical answers do not hit the translation providers again.
        self._translation_cache: Dict[tuple, str] = {}
        self.supported_languages = {
            'en': 'English',
            'es': 'Spanish',
            'fr': 'French',
            'de': 'German',
            'it': 'Italian',
            'pt': 'Portuguese',
            'ru': 'Russian',
            'hi': 'Hindi',
            'bn': 'Bengali',
            'ar': 'Arabic',
            # The six languages the FarmGenius UI offers.
            'kn': 'Kannada',
            'te': 'Telugu',
            'ta': 'Tamil',
            'mr': 'Marathi',
        }
        self._load_translations()
        
    def _load_translations(self):
        """Load translations from disk."""
        self.translations = {}
        try:
            for lang_file in self.data_dir.glob("*.json"):
                with open(lang_file, 'r', encoding='utf-8') as f:
                    lang_code = lang_file.stem
                    self.translations[lang_code] = json.load(f)
            logger.info(f"Loaded translations for {len(self.translations)} languages")
        except Exception as e:
            logger.error(f"Error loading translations: {str(e)}")
            
    def _save_translations(self, lang_code: str):
        """Save translations to disk."""
        try:
            lang_file = self.data_dir / f"{lang_code}.json"
            with open(lang_file, 'w', encoding='utf-8') as f:
                json.dump(self.translations[lang_code], f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving translations for {lang_code}: {str(e)}")
            
    def detect_language(self, text: str) -> Dict[str, Any]:
        """
        Detect the language of the input text.
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Language detection result including:
                - detected_language: Detected language code
                - language_name: Full name of the detected language
                - confidence: Confidence score
                - supported: Whether the language is supported
                - message: Status message
        """
        try:
            if not text or len(text.strip()) < 10:
                return {
                    'detected_language': 'en',
                    'language_name': 'English',
                    'confidence': 0.0,
                    'supported': True,
                    'message': 'Text too short for reliable language detection'
                }
            
            # Get language probabilities
            lang_probabilities = detect_langs(text)
            
            # Get the most likely language
            best_lang = max(lang_probabilities, key=lambda x: x.prob)
            detected_lang = best_lang.lang
            confidence = best_lang.prob
            
            # Check if the detected language is supported
            is_supported = detected_lang in self.supported_languages
            if not is_supported:
                detected_lang = 'en'
                confidence = 1.0
            
            return {
                'detected_language': detected_lang,
                'language_name': self.supported_languages.get(detected_lang, 'Unknown'),
                'confidence': confidence,
                'supported': is_supported,
                'message': 'Language detected successfully'
            }
                
        except LangDetectException as e:
            logger.warning(f"Could not detect language: {str(e)}")
            return {
                'detected_language': 'en',
                'language_name': 'English',
                'confidence': 0.0,
                'supported': True,
                'message': 'Could not detect language, defaulting to English'
            }
        except Exception as e:
            logger.error(f"Error in language detection: {str(e)}")
            return {
                'detected_language': 'en',
                'language_name': 'English',
                'confidence': 0.0,
                'supported': True,
                'message': f'Error detecting language: {str(e)}'
            }
            
    MAX_TRANSLATION_CHARS = 450
    MAX_CACHE_ENTRIES = 500
    #: Google is called in a worker thread and abandoned after this long so a
    #: hung request cannot delay the keyless fallback (or the answer).
    GOOGLE_TIMEOUT_SECONDS = 3.0

    def translate(self, text: str, target_lang: str, source_lang: Optional[str] = None) -> str:
        """
        Translate text to the target language.

        Tries Google first (via deep-translator) and then MyMemory, a keyless
        provider. Returns the original text when every provider fails, so a
        translation outage never breaks the answer.
        """
        if not text or not text.strip() or not target_lang or target_lang == 'en':
            return text

        cache_key = (target_lang, source_lang or 'auto', text)
        cached = self._translation_cache.get(cache_key)
        if cached:
            return cached

        for provider in (self._translate_with_google, self._translate_with_mymemory):
            translated = provider(text, target_lang, source_lang)
            if translated and translated.strip():
                if len(self._translation_cache) >= self.MAX_CACHE_ENTRIES:
                    self._translation_cache.clear()
                self._translation_cache[cache_key] = translated
                return translated

        logger.warning("Translation to %s unavailable; returning the original text", target_lang)
        return text

    def _translate_with_google(
        self, text: str, target_lang: str, source_lang: Optional[str] = None
    ) -> Optional[str]:
        if not getattr(self, "translator_available", False):
            return None

        outcome: Dict[str, str] = {}

        def run() -> None:
            try:
                translator = GoogleTranslator(source=source_lang or 'auto', target=target_lang)
                outcome["text"] = translator.translate(text)
            except Exception as e:  # rate limits, network errors, malformed responses
                outcome["error"] = type(e).__name__

        worker = threading.Thread(target=run, daemon=True, name="fg-google-translate")
        worker.start()
        worker.join(timeout=self.GOOGLE_TIMEOUT_SECONDS)

        if worker.is_alive():
            # The worker is a daemon: it is abandoned, not waited on, so the
            # caller can fall through to MyMemory immediately.
            logger.warning(
                "Google translation timed out after %.1fs; trying fallback",
                self.GOOGLE_TIMEOUT_SECONDS,
            )
            return None
        if "error" in outcome:
            logger.warning("Google translation failed (%s); trying fallback", outcome["error"])
            return None

        translated = outcome.get("text")
        return translated if translated else None

    def _translate_with_mymemory(
        self, text: str, target_lang: str, source_lang: Optional[str] = None
    ) -> Optional[str]:
        """Keyless fallback provider (https://mymemory.translated.net)."""
        source = source_lang if source_lang and source_lang != 'auto' else 'en'
        if source == target_lang:
            return text

        parts: List[str] = []
        for chunk in self._translation_chunks(text):
            try:
                response = requests.get(
                    "https://api.mymemory.translated.net/get",
                    params={"q": chunk, "langpair": f"{source}|{target_lang}"},
                    timeout=6,
                )
                response.raise_for_status()
                payload = response.json()
            except Exception as e:
                logger.warning("MyMemory translation failed (%s)", type(e).__name__)
                return None

            translated = str((payload.get("responseData") or {}).get("translatedText") or "").strip()
            if not translated:
                return None
            upper = translated.upper()
            if "MYMEMORY WARNING" in upper or "QUERY LENGTH LIMIT" in upper:
                return None
            parts.append(translated)

        return ' '.join(parts) if parts else None

    @classmethod
    def _translation_chunks(cls, text: str) -> List[str]:
        """Split text into provider-sized chunks, preferring sentence breaks."""
        chunks: List[str] = []
        current = ''
        for piece in re.findall(r'[^.!?\n]+[.!?\n]*', text):
            if len(current) + len(piece) <= cls.MAX_TRANSLATION_CHARS:
                current += piece
                continue
            if current.strip():
                chunks.append(current)
            if len(piece) <= cls.MAX_TRANSLATION_CHARS:
                current = piece
            else:
                for index in range(0, len(piece), cls.MAX_TRANSLATION_CHARS):
                    chunks.append(piece[index:index + cls.MAX_TRANSLATION_CHARS])
                current = ''
        if current.strip():
            chunks.append(current)
        return chunks or [text]
            
    def get_supported_languages(self) -> Dict[str, str]:
        """
        Get list of supported languages.
        
        Returns:
            dict: Dictionary of language codes and names
        """
        return self.supported_languages
        
    def is_language_supported(self, lang_code: str) -> bool:
        """
        Check if a language is supported.
        
        Args:
            lang_code (str): Language code to check
            
        Returns:
            bool: True if language is supported
        """
        return lang_code in self.supported_languages
        
    def translate_response(self, response: Dict[str, Any], target_lang: str) -> Dict[str, Any]:
        """
        Translate a response dictionary to the target language.
        
        Args:
            response (dict): Response dictionary
            target_lang (str): Target language code
            
        Returns:
            dict: Translated response
        """
        try:
            translated_response = response.copy()
            
            # Translate response text
            if 'response_text' in translated_response:
                translated_response['response_text'] = self.translate(
                    translated_response['response_text'],
                    target_lang
                )
                
            # Translate additional data if present
            if 'additional_data' in translated_response:
                additional_data = translated_response['additional_data']
                
                # Translate recommendation text
                if 'recommendation_text' in additional_data:
                    additional_data['recommendation_text'] = self.translate(
                        additional_data['recommendation_text'],
                        target_lang
                    )
                    
                # Translate crop names
                if 'top_recommendations' in additional_data:
                    for rec in additional_data['top_recommendations']:
                        if 'crop' in rec:
                            rec['crop'] = self.translate(
                                rec['crop'],
                                target_lang
                            )
                            
            return translated_response
            
        except Exception as e:
            logger.error(f"Error translating response: {str(e)}")
            return response  # Return original response if translation fails
            
    def get_language_name(self, lang_code: str) -> str:
        """
        Get the full name of a language from its code.
        
        Args:
            lang_code (str): Language code
            
        Returns:
            str: Language name
        """
        return self.supported_languages.get(lang_code, 'Unknown') 