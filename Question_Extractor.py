from operator import contains
from typing import final

import cv2
from matplotlib.lines import lineStyles
import pymupdf
import numpy as np
import os
import matplotlib.pyplot as plt
import pytesseract
import pandas as pd
import re

from AhoCorasick import AhoCorasick



pytesseract.pytesseract.tesseract_cmd = r'C:/Program Files/Tesseract-OCR/tesseract.exe'

TOPIC_NAMES = {
    # Core Pure 1
    501: "CP1 - Ch 1: Complex Numbers",
    502: "CP1 - Ch 2: Argand Diagrams",
    503: "CP1 - Ch 3: Series",
    504: "CP1 - Ch 4: Roots of Polynomials",
    505: "CP1 - Ch 5: Volumes of Revolution",
    506: "CP1 - Ch 6: Matrices",
    507: "CP1 - Ch 7: Linear Transformations",
    508: "CP1 - Ch 8: Proof by Induction",
    509: "CP1 - Ch 9: Vectors",
    
    # Core Pure 2
    601: "CP2 - Ch 1: Complex Numbers",
    602: "CP2 - Ch 2: Series",
    603: "CP2 - Ch 3: Methods in Calculus",
    604: "CP2 - Ch 4: Volumes of Revolution",
    605: "CP2 - Ch 5: Polar Coordinates",
    606: "CP2 - Ch 6: Hyperbolic Functions",
    607: "CP2 - Ch 7: Methods in Differential Equations",
    608: "CP2 - Ch 8: Modelling with Differential Equations"
}

def clean_ocr_text(raw_text):
    text = raw_text.lower()
    
    text = text.replace('\n', ' ')

    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def setup_scanner(csv_path):
    df = pd.read_csv(csv_path)
    
    keyword_dict = df.groupby('Keyword').apply(
        lambda x: dict(zip(x['Topic_ID'], x['Score']))
    ).to_dict()
    
    scanner = AhoCorasick()
    
    for word, topic_votes in keyword_dict.items():
        scanner.add_keyword(word, topic_votes)
        
    scanner.build_failure_links()
    print(f"Scanner ready! Loaded {len(keyword_dict)} unique keywords.\n")
    return scanner

def contains_symbol(image, symbol_path, threshold=0.8):
    template = cv2.imread(symbol_path, 0)
    
    if len(image.shape) == 3:
        img_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = image

    res = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)
    
    locations = np.where(res > threshold)
    
    if len(locations[0]) > 0:
        return True
        
    return False
def auto_crop_to_ink(wide_image):
    gray = cv2.cvtColor(wide_image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return wide_image 
        
    x, y, w, h = cv2.boundingRect(coords)
    
    padding = 4
    x_start = max(0, x - padding)
    y_start = max(0, y - padding)
    x_end = min(wide_image.shape[1], x + w + padding)
    y_end = min(wide_image.shape[0], y + h + padding)
    
    return wide_image[y_start:y_end, x_start:x_end]

def get_page_number(image, x=142, y=1596, w=20, h=25):
    if image is None: 
        raise ValueError("Image is empty or not loaded correctly.")

    page_crop = image[y: y+h, x - 55 : x+w + 35]
    
    tight_crop = auto_crop_to_ink(page_crop)

    plt.imshow(cv2.cvtColor(tight_crop, cv2.COLOR_BGR2RGB))
    plt.title("Tight Crop Sent to Tesseract")
    plt.axis('off')
    plt.show()

    gray = cv2.cvtColor(tight_crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    custom_config = r'--psm 8 -c tessedit_char_whitelist=0123456789'
    extracted_text = pytesseract.image_to_string(thresh, config=custom_config).strip()

    print(f"Tesseract Read: '{extracted_text}'")

    if extracted_text.isdigit():
        return int(extracted_text)
    elif x < 200 and not extracted_text.isdigit():
        # If the left side failed, automatically check the right side!
        print("Checking right side...")
        text = get_page_number(image, x=1075, y=1596, w=20, h=25)
        return text
    else:
        print("Could not find page number")
        return -1

def get_question(image):
    if image is None: raise IOError('Could not read image')

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    h, w = image.shape[:2]

    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
    v_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel, iterations=2)

    v_contours, _ = cv2.findContours(v_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    v_contours = sorted(v_contours, key=lambda c: cv2.boundingRect(c)[3], reverse=True)

    if len(v_contours) < 2:
        print("Could not find the left/right box borders.")
        raise (Exception("Could not find the left/right box borders."))

    x1, y1, w1, h1 = cv2.boundingRect(v_contours[0])
    x2, y2, w2, h2 = cv2.boundingRect(v_contours[1])

    x_coords = sorted([x1, x2])
    x_start = x_coords[0]
    x_end = x_coords[1] + w2

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
    h_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel, iterations=2)

    h_contours, _ = cv2.findContours(h_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_y_positions = []

    for cnt in h_contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)

        box_width = x_end - x_start
        if bw < (box_width * 0.5): continue

        line_center = bx + (bw // 2)
        page_center = w // 2
        if abs(line_center - page_center) > (w * 0.1): continue

        valid_y_positions.append(by)

    valid_y_positions.sort()

    if len(valid_y_positions) < 2:
        print("Could not find top/bottom lines.")
        raise Exception("Could not find top/bottom lines.")

    y_start = valid_y_positions[0]

    y_end = valid_y_positions[1]

    area = (y_end - y_start) * (x_end - x_start)

    padding = 12
    crop = image[y_start + padding: y_end - padding, x_start + padding: x_end - padding]

    question_image= cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return question_image, area, y_end 

def get_images(pdf_bytes):
    doc = pymupdf.open(stream = pdf_bytes, filetype="pdf")

    image_list = []

    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

        image_list.append(img_bgr)

    return image_list

def find_ans_end(image, start_point):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    lowest_ink = start_point
    
    for cnt in contours:
        x , y , bw, bh = cv2.boundingRect(cnt)
        
        if bw > 10 and bh > 10 and y < 1400:
            lowest = y + bh
            
            if lowest > lowest_ink:
                lowest_ink = lowest
                
    return lowest_ink

def get_questions_from_pdf(Q_pdf, A_pdf):
    IMG_HEIGHT = 1684
    END_OF_PAGE = 1591
    TOP_OF_LINES = 100
    LEFT_WALL = 80
    RIGHT_WALL = 1130
    
    image_list = get_images(Q_pdf)
    ans_list = get_images(A_pdf)
    
    ans_page_nums = list(map(lambda img: get_page_number(img), ans_list[1:]))

    master_scanner = setup_scanner("keywords.csv")

    question_list = []
    success_count = 1
    for i, image in enumerate(image_list):
        question_image, area, y_end = get_question(image)

        if area < 131042:
            continue
        
        ocr_text = pytesseract.image_to_string(question_image, lang="eng")
        
        text = clean_ocr_text(ocr_text)
                
        winning_id, top_score, all_scores = master_scanner.search_and_score(text)
        
        if winning_id != "Unknown":
            winning_topic_name = TOPIC_NAMES.get(winning_id, f"Unknown ID: {winning_id}")
        elif contains_symbol(question_image, "symbols/Integral.png"):
            winning_topic_name = "CP2 - Ch 3: Methods in Calculus"
        elif contains_symbol(question_image, "symbols/Sum.png"):
            winning_topic_name = "CP1 - Ch 3: Series"
        else: 
            winning_topic_name = "Unknown"
        
        question_list.append({"image": question_image, "page": i+1,"end": y_end, "topic": winning_topic_name })
        success_count += 1
    
    final_list = []
    for i, question in enumerate(question_list):
        start_page_num = question["page"]
        start_page_index = ans_page_nums.index(start_page_num)
        
        end_page_num = ans_page_nums[start_page_index + 1] 
        
        model_list = []
        
        if i == len(question_list) - 1:
            end_page_num = len(image_list)
        elif  question_list[i+1]["page"] == end_page_num:
            model_list.append(ans_list[start_page_index][question["end"] - 50 :END_OF_PAGE, LEFT_WALL:RIGHT_WALL])
            final_list.append({'question': question["image"], 'answers': model_list, 'topic': question["topic"]})
            continue
        
        stretch = end_page_num - start_page_num
        
        model_list.append(ans_list[start_page_index][question["end"] - 50 :END_OF_PAGE, LEFT_WALL:RIGHT_WALL])
        
        for j in range(stretch - 1):
            img = ans_list[j + start_page_index + 1][ TOP_OF_LINES:END_OF_PAGE, LEFT_WALL:RIGHT_WALL]
            model_list.append(img)

        
        end_last_page = find_ans_end(ans_list[stretch + start_page_index ], TOP_OF_LINES)
        
        model_list.append(ans_list[stretch + start_page_index ][TOP_OF_LINES:end_last_page, LEFT_WALL:RIGHT_WALL])
        
        final_list.append({'question': question["image"], 'answers': model_list, 'topic': question["topic"]})
    
    for question in final_list:
        Q = question["question"]
        A = question["answers"]
        
        fig, axes = plt.subplots(1, len(A) + 1, figsize=(15, 5))
        
        axes[0].imshow(Q)
        axes[0].axis("off")
        
        for i, answer in enumerate(A):
            axes[i+1].imshow(answer)
            axes[i+1].axis("off")
            
        plt.tight_layout()
        plt.show()
        
        print(question["topic"])
        
        

if __name__ == "__main__":
    get_questions_from_pdf("data/Past_Papers/June 2019 QP.pdf", "data/Model_Answers/June 2019 MA.pdf")