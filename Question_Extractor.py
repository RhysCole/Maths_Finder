from typing import final

import cv2
from matplotlib.lines import lineStyles
import pymupdf
import numpy as np
import os
import matplotlib.pyplot as plt
import pytesseract


pytesseract.pytesseract.tesseract_cmd = r'C:/Program Files/Tesseract-OCR/tesseract.exe'


def get_page_number(image, x=142, y = 1596, w = 20, h = 25):

    if image is None: 
        raise ValueError("Image is empty or not loaded correctly.")

    page_crop = image[y : y+h, x : x+w]
    test_view = image[y : y+h, x : x+950]

    gray = cv2.cvtColor(page_crop, cv2.COLOR_BGR2GRAY)
    
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    custom_config = r'--psm 8 -c tessedit_char_whitelist=0123456789'
    extracted_text = pytesseract.image_to_string(thresh, config=custom_config).strip()

    if extracted_text.isdigit():
        return int(extracted_text)
    elif  x < 200 and not extracted_text.isdigit():
        text = get_page_number(image, x=1075, y = 1596, w = 20, h = 25)
        return text
    else:
        print("could not find page number")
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

def get_images(pdf_path):
    doc = pymupdf.open(pdf_path)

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

def get_questions_from_pdf(pdf_path, ans_path):
    IMG_HEIGHT = 1684
    END_OF_PAGE = 1591
    TOP_OF_LINES = 100
    LEFT_WALL = 80
    RIGHT_WALL = 1130
    
    image_list = get_images(pdf_path)
    ans_list = get_images(ans_path)
    
    ans_page_nums = list(map(lambda img: get_page_number(img), ans_list))

    question_list = []
    success_count = 1
    for i, image in enumerate(image_list):
        question_image, area, y_end = get_question(image)

        if area < 111042:
            continue
        
        question_list.append({"image": question_image, "page": i+1,"end": y_end})
        success_count += 1
    
    final_list = []
    for i, question in enumerate(question_list):
        start_page_num = question["page"]
        try: 
            next_q_start = question_list[i+1]["page"]
            next_q_start_index = ans_page_nums.index(next_q_start)
            end_page_index = ans_page_nums[end_page_index-1]
        except:
            end_page_index = len(ans_page_nums) - 1
        
        model_list = []
        
        start_page_index = ans_page_nums.index(start_page_num)
        stretch = end_page_index - start_page_index
        
        model_list.append(ans_list[i+start_page_index][LEFT_WALL:RIGHT_WALL, y_end:END_OF_PAGE])
        
        for i in range(stretch - 1):
            img = ans_list[i + start_page_index + 1][LEFT_WALL:RIGHT_WALL, TOP_OF_LINES:END_OF_PAGE]
            model_list.append(img)

        
        end_last_page = find_ans_end(ans_list[end_page_index], TOP_OF_LINES)
        
        model_list.append(ans_list[end_page_index][LEFT_WALL:RIGHT_WALL, TOP_OF_LINES:end_last_page])
        
        final_list.append({'question': question, 'answers': model_list})
    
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
        

if __name__ == "__main__":
    get_questions_from_pdf("data/Past_Papers/June 2019 QP.pdf", "data/Model_Answers/June 2019 MA.pdf")