import requests 
from bs4 import BeautifulSoup

def scrape_papers(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')
    
    paper_links = soup.select('div.post-entry div.one_fourth ul.files li a')
    
    print(f"Found {len(paper_links)} papers!\n")
    
    paper_groups = {}
        
    for link in paper_links:
        pdf_url = link.get('href')
        
        url_parts = pdf_url.split('/')
        
        module = url_parts[-3]    
        doc_type = url_parts[-2]  
        filename = url_parts[-1]  
        
        clean_session = filename.replace(' QP.pdf', '').replace(' MS.pdf', '').replace(' MA.pdf', '')
        
        unique_id = f"{module}_{clean_session}"
        
        if unique_id not in paper_groups:
            paper_groups[unique_id] = {}
            
        paper_groups[unique_id][doc_type] = pdf_url

    paired_pipeline = []
    
    for unique_id, docs in paper_groups.items():
        qp_url = docs.get('QP')
        
        if not qp_url:
            continue
            
        answer_url = docs.get('MA')
        if not answer_url:
            answer_url = docs.get('MS') 
            
        paired_pipeline.append((qp_url, answer_url))
        
    return paired_pipeline
    
    
