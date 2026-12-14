"""National scheme catalog shared by the ``/schemes`` API and the chat answer.

The list is a small static national set; it contains no state-specific
entries. Both the schemes page and the chatbot read from here, so chat can
never describe a scheme the page does not list (and vice versa).
"""

from __future__ import annotations

INDIA = "All India"

SCHEMES: list[dict[str, str]] = [
    {
        "scheme_name": "PM-KISAN",
        "category": "Income Support",
        "amount": "₹6,000/year",
        "eligibility": "All farmer families with cultivable land",
        "description": "Direct income support of ₹6,000 per year in three instalments.",
        "link": "https://pmkisan.gov.in",
        "state": INDIA,
    },
    {
        "scheme_name": "Pradhan Mantri Fasal Bima Yojana",
        "category": "Insurance",
        "amount": "Premium subsidy up to 95%",
        "eligibility": "All farmers including sharecroppers and tenant farmers",
        "description": "Crop insurance against loss from natural calamities.",
        "link": "https://pmfby.gov.in",
        "state": INDIA,
    },
    {
        "scheme_name": "Kisan Credit Card",
        "category": "Credit",
        "amount": "Up to ₹3 lakh at 4% p.a.",
        "eligibility": "Farmers, fishers and animal husbandry farmers",
        "description": "Affordable short-term credit for agricultural needs.",
        "link": "https://www.myscheme.gov.in/search/kisan-credit-card",
        "state": INDIA,
    },
    {
        "scheme_name": "PM Krishi Sinchayee Yojana",
        "category": "Irrigation",
        "amount": "55% subsidy on micro-irrigation",
        "eligibility": "All farmers, focus on small and marginal farmers",
        "description": "Micro-irrigation support under 'Har Khet Ko Paani'.",
        "link": "https://pmksy.gov.in",
        "state": INDIA,
    },
    {
        "scheme_name": "Soil Health Card Scheme",
        "category": "Soil Testing",
        "amount": "Free soil testing",
        "eligibility": "All farmers",
        "description": "Soil health cards with crop-wise nutrient recommendations.",
        "link": "https://soilhealth.dac.gov.in",
        "state": INDIA,
    },
    {
        "scheme_name": "e-NAM",
        "category": "Market Access",
        "amount": "Transparent pricing",
        "eligibility": "Farmers registered with an APMC",
        "description": "Online trading platform for agricultural commodities.",
        "link": "https://enam.gov.in",
        "state": INDIA,
    },
]

# How farmers actually name each scheme. The name itself is matched too.
_ALIASES: dict[str, tuple[str, ...]] = {
    "PM-KISAN": ("pm-kisan", "pm kisan", "kisan samman", "income support"),
    "Pradhan Mantri Fasal Bima Yojana": ("pmfby", "fasal bima", "crop insurance"),
    "Kisan Credit Card": ("kcc", "kisan credit card", "credit card"),
    "PM Krishi Sinchayee Yojana": (
        "pmksy",
        "krishi sinchayee",
        "sinchayee",
        "micro-irrigation",
        "micro irrigation",
    ),
    "Soil Health Card Scheme": ("soil health card", "soil health"),
    "e-NAM": ("e-nam", "enam", "online mandi"),
}


def filter_schemes(
    crop: str | None = None, state: str | None = None
) -> list[dict[str, str]]:
    """Filter the national list; a filter that matches nothing returns nothing."""
    schemes = list(SCHEMES)
    if crop and crop.strip().lower() not in {"", "all"}:
        needle = crop.strip().lower()
        schemes = [
            scheme
            for scheme in schemes
            if needle in scheme["description"].lower() or needle in scheme["scheme_name"].lower()
        ]
    if state and state.strip().lower() not in {"", "all"}:
        wanted = state.strip().lower()
        schemes = [
            scheme
            for scheme in schemes
            if scheme["state"].lower() in {INDIA.lower(), wanted}
        ]
    return schemes


def find_schemes_in_query(query: str) -> list[dict[str, str]]:
    """Return the catalog entries named in ``query``."""
    text = query.lower()
    return [
        scheme
        for scheme in SCHEMES
        if scheme["scheme_name"].lower() in text
        or any(alias in text for alias in _ALIASES.get(scheme["scheme_name"], ()))
    ]
