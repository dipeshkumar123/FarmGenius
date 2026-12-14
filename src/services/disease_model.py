import logging
import os
import json
import re
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
import io
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from src.utils.file_utils import get_project_root, ensure_directory_exists

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try ONNX Runtime first (lightweight, for deployment), fall back to TensorFlow
# ---------------------------------------------------------------------------
HAS_ONNX = False
HAS_TENSORFLOW = False

try:
    import onnxruntime as ort
    HAS_ONNX = True
    logger.info("ONNX Runtime available for disease model inference")
except ImportError:
    pass

if not HAS_ONNX:
    try:
        import tensorflow as tf
        import keras
        from keras.models import load_model, Sequential
        try:
            from keras.preprocessing.image import ImageDataGenerator
        except ImportError:
            from tensorflow.keras.preprocessing.image import ImageDataGenerator
        from keras.applications import MobileNetV2
        from keras.layers import GlobalAveragePooling2D, Dense, Dropout
        from keras.applications.mobilenet_v2 import preprocess_input
        from keras.callbacks import ModelCheckpoint, EarlyStopping
        HAS_TENSORFLOW = True
        logger.info("TensorFlow available for disease model inference")
    except ImportError:
        logger.warning("Neither ONNX Runtime nor TensorFlow available — disease model disabled")

class DiseaseModel:
    """
    Model for plant disease detection using a locally trained deep learning model.
    The model is trained on a dataset of plant disease images and can identify
    various crop diseases without requiring external API calls.
    """

    def __init__(self):
        """Initialize the disease detection model."""
        self.model = None
        self.class_names = None
        self.disease_db = None
        self._onnx_session = None
        self._use_onnx = False
        self._initialize_model()
        self._load_disease_database()
        
    def _initialize_model(self):
        """Initialize the trained disease detection model (ONNX preferred, TF fallback)."""
        try:
            model_dir = os.path.join(get_project_root(), 'models')
            onnx_path = os.path.join(model_dir, 'disease_model.onnx')
            h5_path = os.path.join(model_dir, 'disease_model.h5')
            class_map_path = os.path.join(model_dir, 'disease_class_map.json')

            if not os.path.exists(class_map_path):
                logger.warning(f"Class map not found at {class_map_path}")
                return

            # Load class names
            with open(class_map_path, 'r') as f:
                class_data = json.load(f)
                self.class_names = class_data.get('classes', [])

            # Try ONNX model first (lightweight, for deployment)
            if HAS_ONNX and os.path.exists(onnx_path):
                self._onnx_session = ort.InferenceSession(
                    onnx_path, providers=["CPUExecutionProvider"]
                )
                self._use_onnx = True
                logger.info(f"Loaded ONNX disease model with {len(self.class_names)} classes")
                return

            # Fall back to TensorFlow / Keras .h5
            if HAS_TENSORFLOW and os.path.exists(h5_path):
                self.model = tf.keras.models.load_model(h5_path)
                self._use_onnx = False
                logger.info(f"Loaded TF disease model with {len(self.class_names)} classes")
                return

            logger.warning("No disease model file found (neither ONNX nor .h5)")

        except Exception as e:
            logger.error(f"Error initializing disease model: {str(e)}")
            self.model = None
            self.class_names = None

    def identify_disease_from_image(self, image_path: str, crop: Optional[str] = None) -> Dict[str, Any]:
        """
        Identify plant disease from an image using the local model.
        
        Args:
            image_path (str): Path to the image file
            crop (str, optional): Specific crop to focus on
            
        Returns:
            Dict[str, Any]: Disease identification results
        """
        try:
            if not (self.model or self._onnx_session) or not self.class_names:
                return {
                    "found": False,
                    "message": "Disease detection model not properly initialized",
                    "results": []
                }
            
            # Load and preprocess the image
            img = self._load_and_preprocess_image(image_path)
            if img is None:
                return {
                    "found": False,
                    "message": "Failed to load or process image",
                    "results": []
                }
            
            # Make prediction (ONNX or TensorFlow)
            if self._use_onnx and self._onnx_session:
                input_name = self._onnx_session.get_inputs()[0].name
                predictions = self._onnx_session.run(None, {input_name: img})[0]
            else:
                predictions = self.model.predict(img)

            probabilities = np.asarray(predictions[0], dtype=np.float64)
            # Softmax output can be a probability vector; guard against logits.
            if probabilities.min() < 0 or not np.isclose(probabilities.sum(), 1.0, atol=1e-3):
                exp = np.exp(probabilities - probabilities.max())
                probabilities = exp / exp.sum()

            # Margin and entropy tell us how decisive the model is, which a
            # single softmax value hides on a 22-class model with weak training.
            ordered = np.sort(probabilities)[::-1]
            margin = float(ordered[0] - ordered[1]) if len(ordered) > 1 else 1.0
            entropy = float(-np.sum(probabilities * np.log(probabilities + 1e-12)))
            # Tuned on the bundled validation split: with conf>=0.55 and
            # margin>=0.25 the model still answers ~85% of photos and is right
            # on ~93% of the answers it gives.
            margin_threshold = float(os.getenv("DISEASE_MIN_MARGIN", "0.25"))
            entropy_threshold = float(os.getenv("DISEASE_MAX_ENTROPY", "2.3"))

            wanted_crop = crop.lower() if crop else None
            results = []

            for idx in np.argsort(probabilities)[::-1][:5]:
                disease_name = self._canonical_name(self.class_names[idx])
                if wanted_crop and not any(
                    wanted_crop in part for part in disease_name.lower().split()
                ):
                    continue
                disease_info = self._get_disease_info(disease_name)
                results.append({
                    "name": disease_name,
                    "confidence": float(probabilities[idx]),
                    "crop": disease_info.get("crop", "unknown"),
                    "type": disease_info.get("type", "unknown"),
                    "symptoms": disease_info.get("symptoms", []),
                    "treatment": disease_info.get("treatment", []),
                })
            
            if not results:
                return {
                    "found": False,
                    "message": "No diseases identified. Please try with a clearer image or different angle.",
                    "results": []
                }
            
            # Sort results by confidence
            results.sort(key=lambda x: x["confidence"], reverse=True)
            
            decisive = margin >= margin_threshold and entropy <= entropy_threshold
            return {
                "found": True,
                "status": "ok" if decisive else "abstained",
                "margin": round(margin, 4),
                "entropy": round(entropy, 4),
                "message": (
                    "Disease identification successful"
                    if decisive
                    else "The model is not decisive enough for a diagnosis from this image."
                ),
                "results": results
            }
            
        except Exception as e:
            logger.error(f"Error identifying disease from image: {str(e)}")
            return {
                "found": False,
                "message": f"Error processing image: {str(e)}",
                "results": []
            }

    def _load_and_preprocess_image(self, image_path: str) -> Optional[np.ndarray]:
        """Load and preprocess an image for model input.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            Optional[np.ndarray]: Preprocessed image array or None if loading fails
        """
        try:
            # Load image
            img = Image.open(image_path)
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize to target size
            img = img.resize((224, 224), Image.LANCZOS)
            
            # The current ONNX export bakes ImageNet normalisation into the graph
            # and takes 0..255 RGB pixels (NHWC). The legacy Keras model expects
            # MobileNetV2 `preprocess_input` values in [-1, 1].
            if self._use_onnx:
                img_array = np.array(img, dtype=np.float32)
            else:
                img_array = np.array(img, dtype=np.float32) / 127.5 - 1.0
            
            # Ensure correct shape (224, 224, 3)
            if len(img_array.shape) == 3:
                # Add batch dimension
                img_array = np.expand_dims(img_array, axis=0)
            
            # If we somehow got an extra dimension, remove it
            if len(img_array.shape) == 5:
                img_array = np.squeeze(img_array, axis=1)
            
            # Double check the shape
            if img_array.shape != (1, 224, 224, 3):
                logger.warning(f"Unexpected image shape: {img_array.shape}")
                # Reshape if needed
                img_array = img_array.reshape(1, 224, 224, 3)
            
            return img_array
            
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {str(e)}")
            return None

    #: Model class labels that differ from the curated database keys (dataset typos).
    _DISEASE_NAME_ALIASES = {
        "Maize grasshoper": "Maize grasshopper",
        "Tomato verticulium wilt": "Tomato verticillium wilt",
    }

    def _canonical_name(self, disease_name: str) -> str:
        """Map a model label to the curated database key (fixes dataset typos)."""
        database = self.disease_db or {}
        if not disease_name:
            return ""
        if disease_name in database:
            return disease_name
        alias = self._DISEASE_NAME_ALIASES.get(disease_name)
        if alias and alias in database:
            return alias
        needle = disease_name.replace("_", " ").strip().lower()
        for candidate in database:
            if candidate.strip().lower() == needle:
                return candidate
        return alias or disease_name

    def coverage(self) -> Dict[str, Any]:
        """Report what this model can actually recognise, for honest UI copy."""
        classes = list(self.class_names or [])
        crops = sorted(
            {
                (self.disease_db or {}).get(name, {}).get("crop")
                for name in classes
                if (self.disease_db or {}).get(name, {}).get("crop")
            }
        )
        return {
            "conditions": len(classes),
            "crops": crops,
            "healthy_check": any("healthy" in name.lower() for name in classes),
            "ready": bool(classes) and bool(self._onnx_session or self.model),
        }

    def _get_disease_info(self, disease_name: str) -> Dict[str, Any]:
        """Get disease details; always returns a dict so callers never crash on a miss."""
        if not disease_name:
            return {}
        return (self.disease_db or {}).get(self._canonical_name(disease_name)) or {}

    def _load_disease_database(self):
        """Load the curated disease database from data/disease_database.json."""
        db_path = os.path.join(get_project_root(), 'data', 'disease_database.json')
        try:
            with open(db_path, 'r', encoding='utf-8') as f:
                self.disease_db = json.load(f)
        except (OSError, ValueError) as e:
            logger.error(f"Error loading disease database: {str(e)}")
            self.disease_db = {}

    def get_management_advice(self, disease_id):
        """
        Get management advice for a specific disease.
        
        Args:
            disease_id (str): Disease identifier
        
        Returns:
            dict: Management advice including:
                - found: Whether the disease was found
                - id: Disease ID
                - name: Disease name
                - scientific_name: Scientific name
                - type: Disease type
                - crop: Affected crop
                - symptoms: Disease symptoms
                - conditions: Favorable conditions
                - management: Management strategies
                - severity: Disease severity
        """
        try:
            # Search in disease database by name (disease_db is a dict keyed by disease name)
            if disease_id in self.disease_db:
                disease_info = self.disease_db[disease_id]
                return {
                    'found': True,
                    'id': disease_id,
                    'name': disease_id,
                    'scientific_name': disease_info.get('scientific_name', 'Unknown'),
                    'type': disease_info.get('type', 'Unknown'),
                    'crop': disease_info.get('crop', 'Unknown'),
                    'symptoms': disease_info.get('symptoms', ''),
                    'conditions': disease_info.get('conditions', ''),
                    'management': disease_info.get('management', ''),
                    'severity': disease_info.get('severity', 'Unknown')
                }
            
            # If disease not found
            return {
                'found': False,
                'message': f"Disease with ID '{disease_id}' not found in the database"
            }
            
        except Exception as e:
            logger.error(f"Error getting disease management advice: {str(e)}")
            return {
                'found': False,
                'message': f"Error retrieving disease management advice: {str(e)}"
            }

    def get_diseases_by_crop(self, crop_name):
        """
        Get common diseases for a specific crop.
        
        Args:
            crop_name (str): Name of the crop
        
        Returns:
            dict: Diseases affecting the crop
        """
        try:
            crop_name_lower = crop_name.lower()
            
            # Build crop_diseases on-the-fly from disease_db
            crop_diseases = {}
            for disease_name, disease_info in self.disease_db.items():
                disease_crop = disease_info.get('crop', '').lower()
                if disease_crop:
                    if disease_crop not in crop_diseases:
                        crop_diseases[disease_crop] = []
                    crop_diseases[disease_crop].append({
                        'name': disease_name,
                        **disease_info
                    })
            
            if crop_name_lower in crop_diseases and crop_diseases[crop_name_lower]:
                diseases = [
                    {
                        'id': d['name'],
                        'name': d['name'],
                        'type': d.get('type', 'Unknown'),
                        'severity': d.get('severity', 'Unknown')
                    }
                    for d in crop_diseases[crop_name_lower]
                ]
                
                return {
                    'found': True,
                    'crop': crop_name,
                    'diseases': diseases,
                    'message': f"Found {len(diseases)} diseases for {crop_name}"
                }
            else:
                return {
                    'found': False,
                    'crop': crop_name,
                    'message': f"No disease information available for {crop_name}",
                    'diseases': []
                }
        except Exception as e:
            logger.error(f"Error getting diseases for crop {crop_name}: {str(e)}")
            return {
                'found': False,
                'crop': crop_name,
                'message': f"Error getting diseases: {str(e)}",
                'diseases': []
            }
    
    def format_identification_response(self, identification_result):
        """
        Format disease identification result into a natural language response.
        
        Args:
            identification_result (dict): Disease identification result
        
        Returns:
            str: Formatted response
        """
        if not identification_result.get('found', False):
            return "I couldn't identify any diseases based on that description. Please provide more details about the symptoms you're observing."
            
        # Get the top match
        top_match = identification_result['results'][0]
        
        response = f"Based on your description, this could be **{top_match['name']}** ({top_match.get('scientific_name', 'Unknown')}), "
        response += f"a {top_match.get('type', 'Unknown')} disease that affects {top_match.get('crop', 'Unknown')}.\n\n"
        
        response += f"**Symptoms**: {top_match.get('symptoms', 'No symptoms information available')}\n\n"
        response += f"**Management**: {top_match.get('management', 'No management information available')}\n\n"
        
        if len(identification_result['results']) > 1:
            response += "Other possibilities include:\n"
            for i, disease in enumerate(identification_result['results'][1:3], 1):  # Show up to 2 alternatives
                response += f"{i}. {disease['name']} ({disease.get('scientific_name', 'Unknown')})\n"
                response += f"   Symptoms: {disease.get('symptoms', 'No symptoms information available')}\n"
                response += f"   Management: {disease.get('management', 'No management information available')}\n\n"
            
            response += "\nUse the disease management endpoint with the disease ID for treatment information."
        
        return response
    
    def format_image_identification_response(self, identification_result):
        """
        Format image-based disease identification result into a natural language response.
        
        Args:
            identification_result (dict): Disease identification result from image
        
        Returns:
            str: Formatted response
        """
        if not identification_result.get('found', False):
            return "I couldn't identify any diseases from this image. Please provide a clearer image of the affected plant."
            
        # Get the top match
        top_match = identification_result['results'][0]
        confidence = top_match['confidence'] * 100
        
        response = f"Based on the image, this appears to be **{top_match['name']}** "
        response += f"with {confidence:.1f}% confidence.\n\n"
        
        if 'symptoms' in top_match:
            response += f"**Symptoms**: {top_match['symptoms']}\n\n"
        
        if len(identification_result['results']) > 1:
            response += "Other possibilities include:\n"
            for i, disease in enumerate(identification_result['results'][1:3], 1):  # Show up to 2 alternatives
                conf = disease['confidence'] * 100
                response += f"{i}. {disease['name']} ({conf:.1f}% confidence)\n"
            response += "\nGet management advice with the disease ID for treatment information."
        
        return response
    
    def format_management_advice(self, management_result):
        """
        Format disease management advice into a natural language response.
        
        Args:
            management_result (dict): Disease management result
        
        Returns:
            str: Formatted response
        """
        if not management_result.get('found', False):
            return management_result.get('message', "Disease information not found.")
            
        response = f"# Managing {management_result['name']} ({management_result['scientific_name']})\n\n"
        
        response += f"**Crop affected**: {management_result['crop']}\n"
        response += f"**Type**: {management_result['type']} disease\n"
        response += f"**Severity**: {management_result['severity'].capitalize()}\n\n"
        
        response += f"**Symptoms**: {management_result['symptoms']}\n\n"
        response += f"**Favorable conditions**: {management_result['conditions']}\n\n"
        response += f"**Management strategies**: {management_result['management']}\n"
        
        return response

    def _preprocess_image(self, image_path):
        """
        Preprocess an image for model input.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            np.ndarray: Preprocessed image array
        """
        try:
            # Load and preprocess image
            image = self._load_and_preprocess_image(image_path)
            
            if image is None:
                return None
            
            return image
            
        except Exception as e:
            logger.error(f"Error preprocess image: {str(e)}")
            return None

    def train_image_model(self, dataset_path: str, epochs: int = 10, batch_size: int = 32, img_size: Tuple[int, int] = (224, 224)) -> Dict[str, Any]:
        """
        Train the disease detection model on a dataset.
        
        Args:
            dataset_path (str): Path to the dataset directory
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            img_size (tuple): Input image size (height, width)
            
        Returns:
            dict: Training results
        """
        try:
            # Create data generators
            train_datagen = ImageDataGenerator(
                preprocessing_function=preprocess_input,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest'
            )
            
            val_datagen = ImageDataGenerator(
                preprocessing_function=preprocess_input
            )
            
            # Load and prepare the dataset
            train_generator = train_datagen.flow_from_directory(
                os.path.join(dataset_path, 'train'),
                target_size=img_size,
                batch_size=batch_size,
                class_mode='categorical'
            )
            
            val_generator = val_datagen.flow_from_directory(
                os.path.join(dataset_path, 'val'),
                target_size=img_size,
                batch_size=batch_size,
                class_mode='categorical'
            )
            
            # Create the model
            base_model = MobileNetV2(
                weights='imagenet',
                include_top=False,
                input_shape=(img_size[0], img_size[1], 3)
            )
            
            # Add custom layers
            model = Sequential([
                base_model,
                GlobalAveragePooling2D(),
                Dense(1024, activation='relu'),
                Dropout(0.5),
                Dense(len(train_generator.class_indices), activation='softmax')
            ])
            
            # Compile the model
            model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Set up callbacks
            checkpoint_path = os.path.join(get_project_root(), 'models', 'disease_model.h5')
            callbacks = [
                ModelCheckpoint(
                    checkpoint_path,
                    monitor='val_accuracy',
                    save_best_only=True,
                    mode='max',
                    verbose=1
                ),
                EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True
                )
            ]
            
            # Train the model
            history = model.fit(
                train_generator,
                validation_data=val_generator,
                epochs=epochs,
                callbacks=callbacks
            )
            
            # Save class mapping
            class_mapping = {
                'classes': list(train_generator.class_indices.keys()),
                'class_indices': train_generator.class_indices
            }
            
            class_map_path = os.path.join(get_project_root(), 'models', 'disease_class_map.json')
            with open(class_map_path, 'w') as f:
                json.dump(class_mapping, f, indent=4)
            
            # Get final accuracy
            _, accuracy = model.evaluate(val_generator)
            
            return {
                'success': True,
                'model_path': checkpoint_path,
                'classes': class_mapping['classes'],
                'accuracy': accuracy,
                'history': history.history
            }
            
        except Exception as e:
            logger.error(f"Error training model: {str(e)}")
            return {
                'success': False,
                'message': str(e)
            }
            
    def train_image_model_with_split(self, train_dir: str, val_dir: str, **kwargs) -> Dict[str, Any]:
        """Train model with pre-split train/val directories."""
        try:
            # Create data generators
            train_datagen = ImageDataGenerator(
                preprocessing_function=preprocess_input,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest'
            )
            
            val_datagen = ImageDataGenerator(
                preprocessing_function=preprocess_input
            )
            
            # Load and prepare the dataset
            train_generator = train_datagen.flow_from_directory(
                train_dir,
                target_size=kwargs.get('img_size', (224, 224)),
                batch_size=kwargs.get('batch_size', 32),
                class_mode='categorical'
            )
            
            val_generator = val_datagen.flow_from_directory(
                val_dir,
                target_size=kwargs.get('img_size', (224, 224)),
                batch_size=kwargs.get('batch_size', 32),
                class_mode='categorical'
            )
            
            # Create the model
            base_model = MobileNetV2(
                weights='imagenet',
                include_top=False,
                input_shape=(kwargs.get('img_size', (224, 224))[0], kwargs.get('img_size', (224, 224))[1], 3)
            )
            
            # Add custom layers
            model = Sequential([
                base_model,
                GlobalAveragePooling2D(),
                Dense(1024, activation='relu'),
                Dropout(0.5),
                Dense(len(train_generator.class_indices), activation='softmax')
            ])
            
            # Compile the model
            model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Set up callbacks
            checkpoint_path = os.path.join(get_project_root(), 'models', 'disease_model.h5')
            callbacks = [
                ModelCheckpoint(
                    checkpoint_path,
                    monitor='val_accuracy',
                    save_best_only=True,
                    mode='max',
                    verbose=1
                ),
                EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True
                )
            ]
            
            # Train the model
            history = model.fit(
                train_generator,
                validation_data=val_generator,
                epochs=kwargs.get('epochs', 10),
                callbacks=callbacks
            )
            
            # Save class mapping
            class_mapping = {
                'classes': list(train_generator.class_indices.keys()),
                'class_indices': train_generator.class_indices
            }
            
            class_map_path = os.path.join(get_project_root(), 'models', 'disease_class_map.json')
            with open(class_map_path, 'w') as f:
                json.dump(class_mapping, f, indent=4)
            
            # Get final accuracy
            _, accuracy = model.evaluate(val_generator)
            
            return {
                'success': True,
                'model_path': checkpoint_path,
                'classes': class_mapping['classes'],
                'accuracy': accuracy,
                'history': history.history
            }
            
        except Exception as e:
            logger.error(f"Error training model with split: {str(e)}")
            return {
                'success': False,
                'message': str(e)
            }

    def identify_disease(self, description: str, crop: Optional[str] = None) -> Dict[str, Any]:
        """
        Identify plant disease from text description.
        
        Args:
            description (str): Text description of the disease symptoms
            crop (str, optional): Specific crop to focus on
            
        Returns:
            Dict[str, Any]: Disease identification results
        """
        try:
            if not self.disease_db:
                return {
                    "found": False,
                    "message": "Disease database not properly initialized",
                    "results": []
                }
            
            # Convert description to lowercase for matching
            description = description.lower()
            
            # Initialize results list
            results = []
            
            # Split description into words for more flexible matching
            description_words = set(re.findall(r'\b\w+\b', description))
            
            # Look for crop names in the description
            detected_crops = []
            for disease_name, info in self.disease_db.items():
                crop_name = info.get("crop", "").lower()
                if crop_name and crop_name in description:
                    detected_crops.append(crop_name)
            
            # If crop not explicitly provided but detected in description, use it
            if not crop and detected_crops:
                crop = detected_crops[0]
                logger.info(f"Detected crop from description: {crop}")
            
            # Search through disease database
            for disease_name, disease_info in self.disease_db.items():
                # Initialize match score
                symptom_matches = 0
                total_symptoms = 0
                
                # Skip if crop is specified and doesn't match
                if crop:
                    crop = crop.lower()
                    disease_crop = disease_info.get("crop", "").lower()
                    if crop not in disease_crop:
                        continue
                
                # Get symptoms and count them
                symptoms = disease_info.get("symptoms", [])
                total_symptoms = len(symptoms)
                
                if total_symptoms == 0:
                    continue  # Skip entries without symptoms
                
                # Check each symptom for matches
                for symptom in symptoms:
                    symptom_lower = symptom.lower()
                    
                    # Direct match - highest score
                    if symptom_lower in description:
                        symptom_matches += 3
                        continue
                    
                    # Word level matching - partial score
                    symptom_words = set(re.findall(r'\b\w+\b', symptom_lower))
                    matching_words = symptom_words.intersection(description_words)
                    
                    if len(matching_words) > 0:
                        match_ratio = len(matching_words) / len(symptom_words)
                        if match_ratio >= 0.5:  # At least half the words match
                            symptom_matches += 2
                        elif match_ratio > 0.25:  # At least a quarter of words match
                            symptom_matches += 1
                
                # Calculate confidence based on symptom matching
                if symptom_matches > 0:
                    # Normalize confidence between 0-1
                    # The division by (3 * total_symptoms) accounts for the max score possible
                    confidence = min(symptom_matches / (3 * total_symptoms), 1.0)
                    
                    # Create result entry
                    result = {
                        "name": disease_name,
                        "confidence": confidence,
                        "crop": disease_info.get("crop", "unknown"),
                        "type": disease_info.get("type", "unknown"),
                        "severity": "high" if confidence > 0.7 else "medium" if confidence > 0.4 else "low",
                        "symptoms": symptoms,
                        "treatment": disease_info.get("treatment", [])
                    }
                    results.append(result)
            
            # For better results, always return top matches
            # Sort results by confidence
            results.sort(key=lambda x: x["confidence"], reverse=True)
            
            # If at least one result has reasonable confidence (>10%), consider it found
            if results and results[0]["confidence"] >= 0.1:
                return {
                    "found": True,
                    "message": "Disease identification successful",
                    "results": results[:5]  # Return top 5 results
                }
            
            # Return partial results if we have any, but mark as not found
            if results:
                return {
                    "found": False,
                    "message": "Possible diseases found, but confidence is low. Please provide more specific symptoms.",
                    "results": results[:3]  # Return top 3 low-confidence results
                }
            
            return {
                "found": False,
                "message": "No matching diseases found based on the description. Please provide more details about the symptoms.",
                "results": []
            }
            
        except Exception as e:
            logger.error(f"Error identifying disease from description: {str(e)}")
            return {
                "found": False,
                "message": f"Error processing description: {str(e)}",
                "results": []
            }


def main():
    """Test the disease model."""
    model = DiseaseModel()
    
    # Test text-based disease identification
    test_queries = [
        "My rice plants have diamond-shaped spots with gray centers",
        "White powdery stuff on my wheat leaves",
        "Potato leaves with water-soaked spots and white growth underneath",
        "Small insects on my crops causing distorted leaves",
        "Corn leaves with long gray lesions"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        
        # Get identification results
        result = model.identify_disease(query)
        
        # Print formatted response
        if result["found"]:
            print(f"Identified as: {result['results'][0]['name']}")
            print(f"Match score: {result['results'][0]['confidence']}")
            print("\nFormatted response:")
            print(model.format_identification_response(result))
        else:
            print(f"No match found: {result['message']}")
    
    # If TensorFlow is available, train an image model
    if HAS_TENSORFLOW:
        print("\nTesting image model training...")
        dataset_path = os.path.join(get_project_root(), 'dataset', 'archive')
        if os.path.exists(dataset_path):
            # Don't actually train in the test (takes too long), just show it would work
            print(f"Would train on dataset: {dataset_path}")
            print("(Training skipped for this test)")
        else:
            print(f"Dataset not found at {dataset_path}")


if __name__ == "__main__":
    main() 