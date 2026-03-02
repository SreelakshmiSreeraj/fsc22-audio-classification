# FSC-22 Audio Classification Mini-Project

This mini-project implements an end-to-end environmental sound classification pipeline using the FSC-22 dataset.

## Project Overview
The goal of this project is to classify environmental sounds using acoustic features and machine learning.

## Dataset
- FSC-22 Environmental Sound Dataset
- Multi-class, short audio clips
- Pre-segmented and labeled

## Methodology
1. Audio ingestion and validation  
2. Feature extraction (MFCC, spectral features)  
3. Feature preprocessing (scaling, encoding)  
4. Model training using Random Forest  
5. Performance evaluation using accuracy and F1-score  

## Results
- Overall accuracy: **57%**
- Strong performance on acoustically distinct classes (e.g., BirdChirping, WolfHowl)
- Lower performance on overlapping mechanical sounds

## Tools & Libraries
- Python
- Librosa
- NumPy, Pandas
- Scikit-learn

## Notes
Raw audio files were excluded from version control to keep the repository lightweight and reproducible.
