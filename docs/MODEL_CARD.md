# Model Card — FarmGenius

## Crop Recommendation Model
- **Artifact:** `models/crop_recommendation_model.pkl` (v2.0.0)
- **Algorithm:** RandomForestClassifier behind a StandardScaler, GridSearchCV-tuned
- **Features (11):** N, P, K, pH, EC, S, Cu, Fe, Mn, Zn, B
- **Classes:** 15 crops
- **Reported accuracy:** 0.7917 (see `models/model_metadata.json`)
- **Preprocessing:** StandardScaler fit on training data; micronutrients accepted as floats.
- **Known limits:** trained on a single soil-test dataset; recommendations are advisory and should be cross-checked with local KVK guidance.

## Disease Detection Model
- **Artifact:** `models/disease_model.onnx` + `models/disease_class_map.json`
- **Input:** leaf image (ONNX runtime)
- **Classes:** per-crop disease labels including an explicit "healthy" class for each supported crop.
- **Confidence:** per-prediction confidence returned; low-confidence results should be treated as "uncertain" and the farmer directed to upload a clearer image or contact KVK.
- **Reported accuracy:** not tracked in `model_metadata.json` (TODO: add evaluation split + accuracy).
- **Known limits:** class labels contain typos in places; preprocessing must match training (verify `/255` vs `[-1, 1]` normalization before any retrain). Abstention threshold is not yet enforced.

## Chatbot
- **Intent routing:** regex patterns plus an embedding-based FAQ model (`models/faq_embeddings.pkl`) used as a retrieval fallback when no specialized intent matches.
- **LLM:** DeepSeek/OpenRouter, optional; canned fallback text is never labelled as an LLM reply.
- **Honesty rule:** no fabricated prices, dosages, or diagnoses; unavailable data is returned as `available:false` / `estimated:true` with a `source`.