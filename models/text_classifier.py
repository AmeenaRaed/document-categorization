import numpy as np 
from transformers import TFAutoModel
from utils.config import MODEL_NAME
import keras
import tensorflow as tf
from keras import layers

NUM_LABELS = 21

#HELPER
def encode_labels(labels):
    encoded = np.zeros(NUM_LABELS, dtype=np.float32)
    encoded[labels] = 1.0 
    return encoded

#Classification 
def build_classifier():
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
        acrivation="sigmoid",)(x)
    
    model = keras.Model(
        inputs={
            "input_ids": input_ids,
            "attention_mask": attention_mask
        },
        outputs=predictions
    )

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