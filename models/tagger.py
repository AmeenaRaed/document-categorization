import spacy

LANGUAGE_MODELS = {
    "en": "en_core_web_sm",
    "de": "de_core_news_sm",
    "fr": "fr_core_news_sm"
}

models = {}

def tag_document(text, language="en"):

    language = language.split("-")[0].lower()

    if language not in LANGUAGE_MODELS:
        raise ValueError("Unsupported language")

    if language not in models:
        models[language] = spacy.load(LANGUAGE_MODELS[language])

    doc = models[language](text)

    entities = []
    tags = []

    # Extract named entities
    for ent in doc.ents:
        entities.append({
            "text": ent.text,
            "label": ent.label_
        })
        tags.append(ent.text)

    # Extract meaningful noun phrases
    for chunk in doc.noun_chunks:
        if not any(
            chunk.start < ent.end and ent.start < chunk.end
            for ent in doc.ents
        ):
            tags.append(chunk.text)

    # Remove duplicate tags
    tags = list(dict.fromkeys(tags))

    return {
        "tags": tags,
        "entities": entities
    }
