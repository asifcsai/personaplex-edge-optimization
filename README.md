# PersonaPlex on Jetson AGX Orin 64GB

Optimization work on NVIDIA PersonaPlex 7B for real-time full-duplex
speech-to-speech on Jetson AGX Orin.

## Status
RTF 1.64 -> 1.29 (~103 ms/frame vs 80 ms budget), at full 8-codebook quality.

## Weights not included
Download `model_bnb_4bit.pt` from brianmatzelle/personaplex-7b-v1-bnb-4bit.
Base model assets require accepting the NVIDIA Open Model License.

## Run
sudo jetson_clocks    # does not persist across reboot
SSL_DIR=$(mktemp -d)
python -m moshi.server --ssl "$SSL_DIR" \
  --moshi-weight model_bnb_4bit.pt --quantize-4bit \
  --context 750 --num-codebooks 8
