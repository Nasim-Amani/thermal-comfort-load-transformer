"""
Encoder-decoder Transformer for one-hour-ahead load forecasting.

Encoder input : the 24-hour sequence X_t (shape 24 x n)
Decoder input : one token z_{t+1} (shape 1 x n), see src/sequences.py
Output        : forecast of the load at hour t+1
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import losses
from tensorflow.keras.layers import Dropout, LayerNormalization, MultiHeadAttention
from tensorflow.keras.models import Model


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def get_angles(pos, k, d):
    i = k // 2
    return pos / np.power(10000, 2 * i / d)


def positional_encoding(positions, d):
    """Sinusoidal positional encoding of shape (1, positions, d)."""
    angle_rads = get_angles(np.arange(positions)[:, np.newaxis], np.arange(d)[np.newaxis, :], d)
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return tf.cast(angle_rads[np.newaxis, ...], dtype=tf.float32)


def FullyConnected(embedding_dim, fully_connected_dim):
    """Position-wise feed-forward network."""
    return tf.keras.Sequential([
        tf.keras.layers.Dense(fully_connected_dim, activation="relu"),
        tf.keras.layers.Dense(embedding_dim),
    ])


class EncoderLayer(tf.keras.layers.Layer):
    def __init__(self, embedding_dim, num_heads, fully_connected_dim, dropout_rate, layernorm_eps):
        super().__init__()
        depth = embedding_dim // num_heads
        self.mha = MultiHeadAttention(num_heads=num_heads, key_dim=depth, dropout=dropout_rate)
        self.ffn = FullyConnected(embedding_dim, fully_connected_dim)
        self.layernorm1 = LayerNormalization(epsilon=layernorm_eps)
        self.layernorm2 = LayerNormalization(epsilon=layernorm_eps)
        self.dropout_ffn = Dropout(dropout_rate)

    def call(self, x, training=None, mask=None):
        attn_output = self.mha(query=x, value=x, key=x, attention_mask=mask)   # self-attention
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.dropout_ffn(self.ffn(out1), training=training)
        return self.layernorm2(out1 + ffn_output)


class DecoderLayer(tf.keras.layers.Layer):
    def __init__(self, embedding_dim, num_heads, fully_connected_dim, dropout_rate, layernorm_eps):
        super().__init__()
        depth = embedding_dim // num_heads
        self.mha1 = MultiHeadAttention(num_heads=num_heads, key_dim=depth, dropout=dropout_rate)
        self.mha2 = MultiHeadAttention(num_heads=num_heads, key_dim=depth, dropout=dropout_rate)
        self.ffn = FullyConnected(embedding_dim, fully_connected_dim)
        self.layernorm1 = LayerNormalization(epsilon=layernorm_eps)
        self.layernorm2 = LayerNormalization(epsilon=layernorm_eps)
        self.layernorm3 = LayerNormalization(epsilon=layernorm_eps)
        self.dropout_ffn = Dropout(dropout_rate)

    def call(self, x, enc_output, src_mask, tgt_mask, training=None):
        # Block 1: masked self-attention over the decoder token
        attn1, _ = self.mha1(query=x, value=x, key=x, attention_mask=tgt_mask,
                             return_attention_scores=True)
        q1 = self.layernorm1(attn1 + x)

        # Block 2: cross-attention, the decoder attends to all 24 encoder positions
        attn2, _ = self.mha2(q1, enc_output, enc_output, attention_mask=src_mask,
                             return_attention_scores=True)
        attn2 = self.layernorm2(attn2 + q1)

        # Block 3: feed-forward
        ffn_output = self.dropout_ffn(self.ffn(attn2), training=training)
        return self.layernorm3(ffn_output + attn2)


def generate_causal_mask(seq_len):
    """Lower-triangular mask (1 = keep, 0 = drop)."""
    return tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------
def build_transformer_model(input_shape, target_shape, num_layers, embedding_dim, num_heads,
                            fully_connected_dim, dropout_rate, layernorm_eps=1e-6,
                            input_seq_len=24, output_seq_len=1):
    """
    input_shape  : (24, n)  encoder input
    target_shape : (1, n)   decoder token
    Hyperparameters: see TRANSFORMER_PARAMS in src/config.py (Table 4).
    `num_layers` encoder layers and `num_layers` decoder layers are used.

    Optimizer: Adam (beta_1=0.9, beta_2=0.98, epsilon=1e-9), loss: MSE.
    """
    input_a = tf.keras.layers.Input(shape=input_shape, dtype=tf.float32)    # encoder
    input_b = tf.keras.layers.Input(shape=target_shape, dtype=tf.float32)   # decoder

    tgt_mask = generate_causal_mask(output_seq_len)
    src_mask = None   # cross-attention sees all 24 encoder positions

    encoders = [EncoderLayer(embedding_dim, num_heads, fully_connected_dim, dropout_rate, layernorm_eps)
                for _ in range(num_layers)]
    decoders = [DecoderLayer(embedding_dim, num_heads, fully_connected_dim, dropout_rate, layernorm_eps)
                for _ in range(num_layers)]

    # Encoder: linear embedding + positional encoding
    enc = tf.keras.layers.Dense(units=embedding_dim)(input_a)
    enc = tf.keras.layers.Add()([enc, positional_encoding(input_seq_len, embedding_dim)])
    for encoder in encoders:
        enc = encoder(enc)

    # Decoder: linear embedding + positional encoding
    dec = tf.keras.layers.Dense(units=embedding_dim)(input_b)
    dec = tf.keras.layers.Add()([dec, positional_encoding(output_seq_len, embedding_dim)])
    for decoder in decoders:
        dec = decoder(dec, enc, src_mask, tgt_mask)

    y = tf.keras.layers.Dense(units=1)(dec)

    model = Model([input_a, input_b], y, name="Transformer")
    model.compile(optimizer=tf.keras.optimizers.Adam(beta_1=0.9, beta_2=0.98, epsilon=1e-9),
                  loss=losses.MeanSquaredError())
    return model
