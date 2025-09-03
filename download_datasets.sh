#!/bin/bash
set -e

echo "Starting VCTK dataset download and extraction..."
# Download VCTK Corpus
echo "Downloading VCTK Corpus..."
if wget -O VCTK-Corpus.zip https://datashare.ed.ac.uk/bitstream/handle/10283/2651/VCTK-Corpus.zip; then
    echo "Extracting VCTK Corpus..."
    unzip VCTK-Corpus.zip -d audio
    echo "VCTK Corpus extracted successfully"
    rm VCTK-Corpus.zip
else
    echo "Failed to download VCTK Corpus"
    exit 1
fi
