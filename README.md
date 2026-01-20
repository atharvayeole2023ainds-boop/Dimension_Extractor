# CAD Dimension Extractor

This application uses Google Gemini Vision and engineering heuristics to extract dimensions from CAD/engineering drawings.

## Features
- **Single Extraction**: Upload a single drawing and get validated dimensions.
- **Batch Mode**: Process multiple drawings concurrently.
- **CAD Validation**: Uses OpenCV to verify dimensions against geometry (e.g., checking for circles for diameter dimensions).
- **Export**: Download results as CSV.

## How to run on GitHub Codespaces

1. **Open in Codespaces**: Click the "Code" button on your GitHub repository and select "Open with Codespaces".
2. **Install Dependencies**: Once the terminal is ready, run:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the App**: Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
4. **Access the App**: GitHub will show a notification that a process is running on port 8501. Click **"Open in Browser"**.
5. **API Key**: You will need a Google Gemini API key from [Google AI Studio](https://aistudio.google.com/). Enter it in the sidebar of the application.

## Troubleshooting
- **404 Error**: Ensure you select one of the valid models from the dropdown (e.g., `gemini-1.5-flash`).
- **Memory**: The app is optimized for memory, but processing very large batches (50+ images) may require more resources.
