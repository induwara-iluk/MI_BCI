"""ATCNet (Altaheri et al. 2023), Keras 3.

Same layers, in the same order, as `ATCNet_` in MI_BCI/code/augmentation.ipynb (mi_lib.py) with
electrode_attention=False, so the trained `.weights.h5` files load directly. Only inference matters
here, so regularisers and constraints are left out (they do not change the forward pass or the
weight shapes).

The number of input samples only changes the length of the time axis. No weight depends on it, so
the same weights can be loaded into a model built for 1000 samples (4 s) or 1125 samples (4.5 s).
"""
import keras
from keras import layers


def _mha_block(x_in, key_dim=8, num_heads=2, dropout=0.5):
    x = layers.LayerNormalization(epsilon=1e-6)(x_in)
    x = layers.MultiHeadAttention(key_dim=key_dim, num_heads=num_heads, dropout=dropout)(x, x)
    x = layers.Dropout(0.3)(x)
    return layers.Add()([x_in, x])


def _tcn_block(x_in, input_dimension, depth, kernel_size, filters, dropout, activation):
    def conv(x, d):
        return layers.Conv1D(filters, kernel_size=kernel_size, dilation_rate=d, activation="linear",
                             padding="causal")(x)

    def unit(x, d):
        x = conv(x, d); x = layers.BatchNormalization()(x); x = layers.Activation(activation)(x)
        x = layers.Dropout(dropout)(x)
        x = conv(x, d); x = layers.BatchNormalization()(x); x = layers.Activation(activation)(x)
        return layers.Dropout(dropout)(x)

    block = unit(x_in, 1)
    res = x_in if input_dimension == filters else layers.Conv1D(filters, 1, padding="same")(x_in)
    out = layers.Activation(activation)(layers.Add()([block, res]))
    for i in range(depth - 1):
        block = unit(out, 2 ** (i + 1))
        out = layers.Activation(activation)(layers.Add()([block, out]))
    return out


def build_atcnet(n_classes=4, in_chans=8, in_samples=1000, n_windows=5, eegn_F1=16, eegn_D=2,
                 eegn_kernelSize=64, eegn_poolSize=7, eegn_dropout=0.3, tcn_depth=2, tcn_kernelSize=4,
                 tcn_filters=32, tcn_dropout=0.3, tcn_activation="elu"):
    """Input shape (batch, 1, in_chans, in_samples); output: softmax class probabilities."""
    F1, D = eegn_F1, eegn_D
    F2 = F1 * D
    inp = keras.Input(shape=(1, in_chans, in_samples), name="eeg")
    x = layers.Permute((3, 2, 1))(inp)                                    # (B, T, C, 1)

    b1 = layers.Conv2D(F1, (eegn_kernelSize, 1), padding="same", use_bias=False, name="temporal_conv")(x)
    b1 = layers.BatchNormalization(axis=-1, name="temporal_bn")(b1)
    b2 = layers.DepthwiseConv2D((1, in_chans), depth_multiplier=D, use_bias=False, name="spatial_depthwise")(b1)
    b2 = layers.BatchNormalization(axis=-1)(b2)
    b2 = layers.Activation("elu")(b2)
    b2 = layers.AveragePooling2D((8, 1))(b2)
    b2 = layers.Dropout(eegn_dropout)(b2)
    b3 = layers.Conv2D(F2, (16, 1), use_bias=False, padding="same")(b2)
    b3 = layers.BatchNormalization(axis=-1)(b3)
    b3 = layers.Activation("elu")(b3)
    b3 = layers.AveragePooling2D((eegn_poolSize, 1))(b3)
    b3 = layers.Dropout(eegn_dropout)(b3)
    block1 = layers.Lambda(lambda t: t[:, :, -1, :])(b3)                   # (B, T', F2)

    outs = []
    for i in range(n_windows):
        st, end = i, block1.shape[1] - n_windows + i + 1
        block2 = layers.Lambda(lambda t, s=st, e=end: t[:, s:e, :])(block1)
        block2 = _mha_block(block2)
        block3 = _tcn_block(block2, input_dimension=F2, depth=tcn_depth, kernel_size=tcn_kernelSize,
                            filters=tcn_filters, dropout=tcn_dropout, activation=tcn_activation)
        block3 = layers.Lambda(lambda t: t[:, -1, :])(block3)
        outs.append(layers.Dense(n_classes)(block3))
    fused = layers.Average()(outs) if len(outs) > 1 else outs[0]
    out = layers.Activation("softmax", name="softmax")(fused)
    return keras.Model(inputs=inp, outputs=out, name="ATCNet")
