"""
disease_info.py
----------------
A small local "knowledge base" that maps a predicted class name to
human-readable information: description, symptoms and suggested
treatment/prevention steps.

This is intentionally kept as a plain Python dictionary (instead of a
database) so the project stays dependency-free and easy to read.

NOTE: The keys here follow the PlantVillage folder-naming convention
(e.g. "Tomato___Late_blight"). If you train on a different dataset,
update this dictionary to match your class names - the app will fall
back to a generic message for any class it doesn't recognize.
"""

DISEASE_INFO = {
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "condition": "Late Blight",
        "is_healthy": False,
        "description": "A fast-spreading fungal-like disease caused by Phytophthora infestans. "
                        "It thrives in cool, wet weather and can destroy a field within days.",
        "symptoms": "Irregular water-soaked patches on leaves that turn brown/black, "
                     "white fungal growth on the underside of leaves in humid conditions, "
                     "and dark lesions on stems and fruit.",
        "treatment": "Remove and destroy infected plants immediately. Apply a copper-based "
                      "fungicide or chlorothalonil. Avoid overhead watering and improve air "
                      "circulation between plants.",
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "condition": "Early Blight",
        "is_healthy": False,
        "description": "Caused by the fungus Alternaria solani, usually affecting older, "
                        "lower leaves first.",
        "symptoms": "Dark concentric 'target-board' rings on leaves, yellowing around the "
                     "spots, and eventual leaf drop.",
        "treatment": "Prune affected leaves, rotate crops yearly, mulch the soil to prevent "
                      "spore splash, and apply a fungicide containing mancozeb or copper.",
    },
    "Tomato___healthy": {
        "crop": "Tomato",
        "condition": "Healthy",
        "is_healthy": True,
        "description": "No visible disease symptoms detected.",
        "symptoms": "N/A",
        "treatment": "Keep up good practices: consistent watering, adequate spacing, and "
                      "periodic inspection for pests.",
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "condition": "Late Blight",
        "is_healthy": False,
        "description": "The same pathogen responsible for the Irish Potato Famine "
                        "(Phytophthora infestans). Extremely destructive in cool, damp weather.",
        "symptoms": "Dark, water-soaked blotches on leaves with pale green borders, and "
                     "brown rot inside tubers.",
        "treatment": "Destroy infected foliage, ensure good drainage, avoid excess nitrogen, "
                      "and apply fungicide preventatively before wet seasons.",
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "condition": "Early Blight",
        "is_healthy": False,
        "description": "A common fungal disease caused by Alternaria solani, typically "
                        "appearing later in the growing season.",
        "symptoms": "Brown spots with concentric rings, mostly on older leaves.",
        "treatment": "Remove infected leaves, rotate crops, and use a fungicide labeled for "
                      "early blight.",
    },
    "Potato___healthy": {
        "crop": "Potato",
        "condition": "Healthy",
        "is_healthy": True,
        "description": "No visible disease symptoms detected.",
        "symptoms": "N/A",
        "treatment": "Continue regular monitoring and balanced fertilization.",
    },
    "Corn_(maize)___Common_rust_": {
        "crop": "Corn (Maize)",
        "condition": "Common Rust",
        "is_healthy": False,
        "description": "Caused by the fungus Puccinia sorghi. Spreads via windborne spores.",
        "symptoms": "Small, reddish-brown, raised pustules on both leaf surfaces.",
        "treatment": "Plant resistant hybrids, and apply a foliar fungicide if the infection "
                      "appears before tasseling.",
    },
    "Corn_(maize)___healthy": {
        "crop": "Corn (Maize)",
        "condition": "Healthy",
        "is_healthy": True,
        "description": "No visible disease symptoms detected.",
        "symptoms": "N/A",
        "treatment": "Maintain crop rotation and monitor for pests.",
    },
    "Apple___Apple_scab": {
        "crop": "Apple",
        "condition": "Apple Scab",
        "is_healthy": False,
        "description": "A fungal disease caused by Venturia inaequalis, common in humid climates.",
        "symptoms": "Olive-green to black velvety spots on leaves and fruit; infected leaves "
                     "may curl and drop early.",
        "treatment": "Rake and destroy fallen leaves, prune for airflow, and apply fungicide "
                      "at bud break.",
    },
    "Apple___healthy": {
        "crop": "Apple",
        "condition": "Healthy",
        "is_healthy": True,
        "description": "No visible disease symptoms detected.",
        "symptoms": "N/A",
        "treatment": "Continue routine orchard maintenance and pruning.",
    },
}

# Generic fallback used whenever the predicted class isn't in the dictionary above.
DEFAULT_INFO = {
    "crop": "Unknown",
    "condition": "Unrecognized class",
    "is_healthy": None,
    "description": "This class wasn't found in the local knowledge base. Add an entry to "
                    "disease_info.py with the exact folder/class name from your dataset "
                    "to show details for it here.",
    "symptoms": "N/A",
    "treatment": "N/A",
}


def get_disease_info(class_name: str) -> dict:
    """Look up disease info for a predicted class, with a safe fallback."""
    return DISEASE_INFO.get(class_name, DEFAULT_INFO)
