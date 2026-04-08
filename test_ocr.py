from PIL import Image
import pytesseract

img = Image.open("data/whatsapp1.png")  # change to your file name
text = pytesseract.image_to_string(img)

print(text)