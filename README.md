# CGSR-DBSwinNet

**CGSR-DBSwinNet** is a dual-branch Swin–CNN architecture for skin lesion segmentation in dermoscopic images. It combines the contextual representations of a Swin Transformer with the local spatial details captured by a convolutional encoder.

## Architecture

The network has three main parts:

1. **Dual-branch Swin–CNN encoder.** Both branches process the same image and produce features at four spatial scales. A depth-selective fusion mechanism controls which encoder stages combine the two branches. In the full model, fusion is applied at all four stages.

2. **ASPP-MSA bottleneck.** Atrous spatial pyramid pooling collects information at multiple receptive-field scales. Channel and spatial attention then recalibrate the aggregated features before decoding.

3. **CGSR-scSE decoder.** At each decoder stage, a semantic context token is extracted from a deeper encoder feature and used to refine the corresponding high-resolution skip feature. The refined skip feature is combined with the upsampled decoder feature and recalibrated through spatial–channel squeeze-and-excitation.

The final segmentation head produces a pixel-level lesion probability map.

## Design motivation

Skin lesions can have irregular shapes, low-contrast boundaries, and visual artifacts. CGSR-DBSwinNet is designed to combine local image detail with broader semantic context and to refine skip features before they enter the decoder.

## Availability

This page describes the proposed architecture. The scope and timing of any code or model-weight release will be stated here when finalized.

## Citation

Citation details will be added when the manuscript is available.
