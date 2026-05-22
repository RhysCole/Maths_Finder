# Automated A-Level Mathematics Parsing Pipeline

A full-stack, hardware-hosted educational tool engineered to solve a specific academic bottleneck: the inability for students to easily isolate and practice weak topics in Further Mathematics past papers. 

## Tech Stack
* **Data Extraction:** Python Web Scraper, OpenCV, Tesseract OCR
* **Classification Algorithm:** Aho-Corasick Algorithm, Keyword Clustering
* **Frontend / Server:** React, Node.js
* **Hosting Hardware:** Raspberry Pi OS

## The Architecture
This project required building an end-to-end automated data pipeline:
1. **Ingestion & Computer Vision:** Scraped raw PDF past papers and utilized OpenCV to physically slice individual questions into distinct image files, matching them programmatically to their model answers.
2. **Text Extraction & Classification:** Passed the images through the Tesseract OCR engine to extract raw text. I then implemented an Aho-Corasick string-matching algorithm combined with keyword clustering to automatically classify the unstructured text into specific mathematical topics.
3. **Deployment & Concurrency:** Hosted the resulting React application on a standalone Raspberry Pi web server. 

## Iterative Refactoring
Following initial distribution to users, I received feedback regarding high concurrent load times. This required me to critically review the system architecture, optimizing the volume of image data fed into the model and restructuring the server logic to handle multiple simultaneous requests efficiently.
