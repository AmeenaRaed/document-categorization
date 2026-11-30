import re
import spacy
import unicodedata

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
    words = set(re.findall(r"\b\w+\b", text.casefold()))
    de_markers = {"der", "die", "das", "und", "ist", "nicht", "für"}
    fr_markers = {"le", "la", "les", "des", "est", "avec", "pour"}

    scores = {
        "de": len(words & de_markers),
        "fr": len(words & fr_markers)
    }
    return max(scores, key=scores.get) if max(scores.values()) > 0 else "en"


def _normalize_for_matching(text):
    normalized = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _format_tags(doc, text, language):
    entities = []
    tags = []
    contexts = []
    words = set(re.findall(r"\b\w+\b", _normalize_for_matching(text)))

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
        if any(term in words for term in terms):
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


def tag_documents_batch(texts, language="en", batch_size=64):
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if len(texts) == 0:
        return []

    languages = [
        detect_language(text) if language == "auto" else language.split("-")[0].lower()
        for text in texts
    ]
    if any(selected not in LANGUAGE_MODELS for selected in languages):
        raise ValueError("Unsupported language")

    results = [None] * len(texts)
    indices_by_language = {}
    for index, selected in enumerate(languages):
        indices_by_language.setdefault(selected, []).append(index)

    for selected, indices in indices_by_language.items():
        if selected not in models:
            models[selected] = spacy.load(LANGUAGE_MODELS[selected])
        nlp = models[selected]
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            batch_texts = [texts[index] for index in batch_indices]
            for index, doc in zip(batch_indices, nlp.pipe(batch_texts, batch_size=batch_size)):
                results[index] = _format_tags(doc, texts[index], selected)
    return results


def tag_document(text, language="en"):
    return tag_documents_batch([text], language)[0]
