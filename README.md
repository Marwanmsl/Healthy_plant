# 🌿 AI Leaf Disease Detection System

## Overview

AI Leaf Disease Detection is an intelligent desktop application designed to analyze plant leaf images and identify potential diseases using Vision Language Models (VLMs).

Developed with Python, PyQt6, and Ollama, the application uses the Gemma 3 4B vision model to examine uploaded leaf images, recognize visible symptoms, assess plant health, and generate AI-powered recommendations for disease management.

The application provides an interactive dashboard where users can upload leaf images, view analysis results, and export structured disease reports in JSON format.

## Features

- **AI-Based Disease Analysis:** Uses the Gemma 3 Vision model through Ollama to analyze leaf images.
- **Plant Identification:** Attempts to identify the plant species from visual information.
- **Symptom Detection:** Identifies visible symptoms such as discoloration, spots, and other abnormalities.
- **Health Assessment:** Classifies the leaf as apparently healthy, diseased, or uncertain.
- **Disease Identification:** Suggests potential diseases when supported by visible evidence.
- **Treatment Recommendations:** Provides possible treatment and prevention suggestions.
- **Interactive Desktop Dashboard:** Modern dark-themed GUI developed using PyQt6.
- **Background Processing:** Runs AI inference in a separate QThread to keep the interface responsive.
- **JSON Report Export:** Saves analysis results as structured JSON files.

## Technologies Used

- Python
- PyQt6
- Ollama
- Gemma 3 4B Vision Model
- JSON
- Multimodal AI / Vision Language Models

## Application Workflow

1. Upload a plant leaf image.
2. The application sends the image to the local Ollama service.
3. Gemma 3 analyzes the image and identifies visible symptoms.
4. The model generates a structured JSON assessment.
5. The dashboard displays plant identification, health status, possible disease, confidence, and recommendations.
6. Export the analysis report as a JSON file.

## Important Note

This application provides an AI-generated visual assessment, not a confirmed plant pathology diagnosis. Results may be affected by image quality, lighting, plant species, and model limitations. Professional verification is recommended before applying treatments.
