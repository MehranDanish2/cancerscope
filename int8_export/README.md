# CancerScope - Virchow2 INT8 (W8A8) export

Research prototype, not for diagnosis. Contains Virchow2-derived weights: Virchow2 licence terms apply - keep private.

## Files
| File | Contents |
|---|---|
| virchow2_int8.safetensors | everything below in one file (Python: `load_export()` in int8_finalize.py) |
| weights_int8.bin | INT8 weights of the 128 Linear layers, row-major [out, in], 64-byte aligned |
| bias_int32.bin | per-layer INT32 bias = round(bias / (act_scale * weight_scale)) |
| params_fp32.bin | FP32: per-channel weight scales, biases, LayerNorm, LayerScale, patch embedding, position embedding, CLS/register tokens |
| manifest.json | name, file, byte offset, dtype and shape of every array + model spec + preprocessing + thresholds |
| virchow2_config.json | original timm architecture config |
| heads/classifier.npz | linear classifier as plain arrays (no sklearn) |
| heads/seg_e2_s*.safetensors | the 3 segmentation heads (FP32, ~3.7M params each) |
| heads/heads.json | how the heads are applied + thresholds |
| golden/tile_NNNN.npz | reference vectors for one fold-3 tile, for testbenches |

## INT8 Linear layer (runs in the PL) - qkv, attn.proj, mlp.fc1, mlp.fc2 of every block
    xq[k]  = clamp(round(x[k] / act_scale), -127, 127)            # INT8, one scale per layer
    acc[o] = sum_k xq[k] * wq[o, k]                               # INT8 x INT8 -> INT32
    y[o]   = acc[o] * act_scale * weight_scale[o] + bias[o]       # FP32 (or: (acc + bias_int32) * scale)

## FP32 parts (PS side), per block (timm VisionTransformer, pre-norm, LayerScale)
    x = x + ls1.gamma * attn.proj( softmax(q k^T / sqrt(80)) v )   with q,k,v = split(attn.qkv(norm1(x))), 16 heads x 80
    h = mlp.fc1(norm2(x));  h1, h2 = split(h, 2);  x = x + ls2.gamma * mlp.fc2( SiLU(h1) * h2 )
Final: norm(x). Tokens: [CLS, 4 register, 256 patch]. Hooked block outputs (taps): [7, 15, 23].

## Decision
cancer if p >= 0.6341 (temperature 1.0414); seg thresholds [0.6, 0.55, 0.55] (ensemble = mean).
These were re-tuned for INT8 on fold 2 (validation).

## Golden vectors (golden/tile_NNNN.npz)
image_uint8, input_preprocessed, block0_input (tokens entering block 0), for each Linear of block 0:
`..._in_int8`, `..._acc_int32` (exact), `..._out_fp32`; tap block outputs, final_output_normed, cls_feature, logit,
cancer_prob, seg_prob_per_seed, seg_prob_ensemble. A hardware INT8 layer must reproduce `acc_int32` bit-exactly.
