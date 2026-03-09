import os
import google.generativeai as genai
from PIL import Image

def test_gemini():
    api_key = input("Enter Gemini API Key: ")
    genai.configure(api_key=api_key)
    
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Create a dummy image for testing
        img = Image.new('RGB', (100, 100), color = 'red')
        
        prompt = "This is a test image. Please reply with the word 'SUCCESS'."
        print("Sending request to Gemini...")
        response = model.generate_content([prompt, img])
        print("Response:", response.text)
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    test_gemini()
