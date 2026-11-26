import spacy

LANGUAGE_MODELS = {
    "en": "en_core_web_sm",
    "de": "de_core_news_sm",
    "fr": "fr_core_news_sm"
}

models = {}

CONTEXT_TERMS = {
    "en": {
        "legal": ["law", "court", "regulation", "legal", "contract", "commission", "article"],
        "economy": ["market", "trade", "economy", "finance", "budget", "tax", "bank"],
        "health": ["health", "medical", "patient", "hospital", "disease", "medicine"],
        "technology": ["technology", "software", "computer", "data", "digital", "system"],
        "education": ["education", "school", "student", "teacher", "university", "training"],
        "environment": ["environment", "climate", "energy", "pollution", "nature", "renewable"]
    },
    "de": {
        "recht": ["gesetz", "gericht", "verordnung", "vertrag", "kommission", "artikel"],
        "wirtschaft": ["markt", "handel", "wirtschaft", "finanzen", "haushalt", "steuer", "bank"],
        "gesundheit": ["gesundheit", "medizin", "patient", "krankenhaus", "krankheit"],
        "technologie": ["technologie", "software", "computer", "daten", "digital", "system"],
        "bildung": ["bildung", "schule", "student", "universitat", "ausbildung"],
        "umwelt": ["umwelt", "klima", "energie", "verschmutzung", "natur"]
    },
    "fr": {
        "juridique": ["loi", "tribunal", "reglement", "contrat", "commission", "article"],
        "economie": ["marche", "commerce", "economie", "finance", "budget", "impot", "banque"],
        "sante": ["sante", "medical", "patient", "hopital", "maladie", "medicament"],
        "technologie": ["technologie", "logiciel", "ordinateur", "donnees", "numerique", "systeme"],
        "education": ["education", "ecole", "eleve", "enseignant", "universite", "formation"],
        "environnement": ["environnement", "climat", "energie", "pollution", "nature"]
    }
}

def detect_language(text):
    normalized = text.lower()
    de_markers = (" der ", " die ", " das ", " und ", " ist ", " nicht ", " für ")
    fr_markers = (" le ", " la ", " les ", " des ", " est ", " avec ", " pour ")
    padded = f" {normalized} "

    scores = {
        "de": sum(padded.count(marker) for marker in de_markers),
        "fr": sum(padded.count(marker) for marker in fr_markers)
    }
    return max(scores, key=scores.get) if max(scores.values()) > 0 else "en"

def tag_document(text, language="en"):
    language = language.split("-")[0].lower() if language != "auto" else detect_language(text)

    if language not in LANGUAGE_MODELS:
        raise ValueError("Unsupported language")

    if language not in models:
        models[language] = spacy.load(LANGUAGE_MODELS[language])

    doc = models[language](text)

    entities = []
    tags = []
    contexts = []
    lower_text = text.lower()
    words = set(lower_text.replace(",", " ").replace(".", " ").split())

    # Extract named entities
    for ent in doc.ents:
        entities.append({
            "text": ent.text,
            "label": ent.label_
        })
        tags.append(ent.text)
        sentence = next((sent.text.strip() for sent in doc.sents if ent.start >= sent.start and ent.end <= sent.end), "")
        contexts.append({
            "text": ent.text,
            "entity_type": ent.label_,
            "sentence": sentence
        })

    # Extract meaningful noun phrases
    for chunk in doc.noun_chunks:
        if not any(
            chunk.start < ent.end and ent.start < chunk.end
            for ent in doc.ents
        ):
            if len(chunk.text.strip()) > 2:
                tags.append(chunk.text.strip())

    # Add context tags only when their keywords occur in the document.
    for context_tag, terms in CONTEXT_TERMS[language].items():
        if any(term in lower_text for term in terms):
            tags.append(context_tag)

    # Remove duplicate tags without changing their first-seen order.
    unique_tags = []
    seen = set()
    for tag in tags:
        normalized = " ".join(tag.split()).lower()
        if normalized not in seen:
            seen.add(normalized)
            unique_tags.append(tag)

    return {
        "tags": unique_tags,
        "entities": entities,
        "contexts": contexts,
        "language": language
    }
