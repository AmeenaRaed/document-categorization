import numpy as np 
from transformers import AutoConfig, AutoTokenizer, TFAutoModel
from utils.config import MODEL_NAME, ADD_SPECIAL_TOKENS, MAX_LENGTH, PADDING, TRUNCATION
import tensorflow as tf
import tf_keras as keras
from tf_keras import layers
import json
from pathlib import Path
from utils.text_preprocessing import text_tokenization
from utils.transfer_learning import get_encoder

NUM_LABELS = 21
 
LABEL_IDS = [
    "100149", "100160", "100148", "100147", "100152",
    "100143", "100156", "100158", "100154", "100153",
    "100142", "100145", "100150", "100162", "100159",
    "100144", "100151", "100157", "100161", "100146",
    "100155"
]

LABEL_NAMES = [
    "Social Questions",
    "Industry",
    "Finance",
    "Economics, Trade and Commerce",
    "Business and Competition",
    "International Relations",
    "Agriculture, Forestry and Fisheries",
    "Production, Technology and Research",
    "Transport",
    "Employment and Working Conditions",
    "Politics",
    "Law",
    "Education and Communications",
    "International Organisations",
    "Energy",
    "European Union",
    "Science",
    "Agri-foodstuffs",
    "Geography",
    "Economics",
    "Environment"
]

#HELPER
def encode_labels(labels):
    encoded = np.zeros(NUM_LABELS, dtype=np.float32)
    encoded[labels] = 1.0 
    return encoded

#Classification 
def build_classifier(encoder=None, compile_for_training=True):
    if encoder is None:
        encoder = TFAutoModel.from_pretrained(MODEL_NAME)
    
    #inputs 
    input_ids = keras.Input(
        shape=(None,),
        dtype=tf.int32,
        name="input_ids"
    )
    attention_mask = keras.Input(
        shape=(None,),
        dtype=tf.int32,
        name="attention_mask"
    )
    
    outputs = encoder(
        input_ids=input_ids,
        attention_mask=attention_mask
    )
    
    # Use the first token representation
    pooled_output = outputs.last_hidden_state[:, 0, :]

    # Classification head
    x = layers.Dropout(0.2)(pooled_output) #randomly drops some values during training
    
    predictions = layers.Dense(
        NUM_LABELS,
        activation="sigmoid")(x)
    
    model = keras.Model(
        inputs={
            "input_ids": input_ids,
            "attention_mask": attention_mask
        },
        outputs=predictions
    )

    if compile_for_training:
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=2e-5
            ),
            loss="binary_crossentropy",
            metrics=[
                keras.metrics.BinaryAccuracy(
                    name="binary_accuracy"
                )
            ]
        )
    
    return model


###HELPERS

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "trained_classifier"

def save_classifier(model, tokenizer, directory):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Model directory is not empty: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    encoder = get_encoder(model)
    encoder.config.save_pretrained(directory / "encoder")
    tokenizer.save_pretrained(directory / "tokenizer")
    tf.train.Checkpoint(encoder=encoder, head=model.layers[-1]).write(str(directory / "classifier"))
    metadata = {
        "weights_format": "tf_checkpoint",
        "label_ids": LABEL_IDS,
        "label_names": LABEL_NAMES,
        "max_length": MAX_LENGTH,
        "truncation": TRUNCATION,
        "padding": PADDING,
        "add_special_tokens": ADD_SPECIAL_TOKENS,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_classifier(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata["label_ids"] != LABEL_IDS or metadata["label_names"] != LABEL_NAMES:
        raise ValueError("Saved classifier labels do not match the current classifier.")
    config = AutoConfig.from_pretrained(directory / "encoder", local_files_only=True)
    encoder = TFAutoModel.from_config(config)
    model = build_classifier(encoder=encoder, compile_for_training=False)
    if metadata.get("weights_format") == "tf_checkpoint":
        tf.train.Checkpoint(encoder=encoder, head=model.layers[-1]).read(
            str(directory / "classifier")
        ).assert_consumed()
    elif metadata.get("weights_format") is None:
        model.load_weights(str(directory / "classifier.weights.h5"))
    else:
        raise ValueError(f"Unsupported classifier weights format: {metadata['weights_format']}")
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True)
    return model, tokenizer, metadata


def predict_categories(text, model, tokenizer, metadata):
    return predict_categories_batch([text], model, tokenizer, metadata)[0]


def predict_categories_batch(texts, model, tokenizer, metadata, batch_size=32):
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if len(texts) == 0:
        return []

    results = []
    for start in range(0, len(texts), batch_size):
        tokens = text_tokenization(
            texts[start:start + batch_size],
            tokenizer=tokenizer,
            padding=True,
            max_length=metadata["max_length"],
            truncation=metadata["truncation"],
            add_special_tokens=metadata["add_special_tokens"],
        )
        inputs = {
            key: np.asarray(tokens[key], dtype=np.int32)
            for key in ("input_ids", "attention_mask")
        }
        probabilities = model(inputs, training=False).numpy()
        results.extend(
            dict(zip(metadata["label_names"], row.tolist()))
            for row in probabilities
        )
    return results
