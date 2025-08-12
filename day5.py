

import os
import requests
import json
from bs4 import BeautifulSoup
import ollama


from dotenv import load_dotenv

load_dotenv(override=True)


MODEL = "llama3.2"
HEADERS = {

}



class Website:
    def __init__(self, url):
        self.url = url
        response = requests.get(url, headers=HEADERS)
        self.body = response.content
        soup = BeautifulSoup(self.body, 'html.parser')
        self.title = soup.title.string if soup.title else "No title found"
        if soup.body:
            for irrelevant in soup.body(["script", "style", "img", "input"]):
                irrelevant.decompose()
            self.text = soup.body.get_text(separator="\n", strip=True)
        else:
            self.text = ""
        self.links = [link.get('href') for link in soup.find_all('a') if link.get('href')]

    def get_contents(self):
        return f"Webpage Title:\n{self.title}\nWebpage Contents:\n{self.text}\n\n"



LINK_SYSTEM_PROMPT = """
You are provided with a list of links found on a webpage. 
Decide which links are relevant for a company brochure (e.g., About, Careers, Company pages).
Respond in valid JSON format like this:
{
    "links": [
        {"type": "about page", "url": "https://full.url/about"},
        {"type": "careers page", "url": "https://full.url/careers"}
    ]
}
"""



def get_links(url):
    website = Website(url)
    user_prompt = f"Here are the links from {website.url}:\n" + "\n".join(website.links)

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": LINK_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ]
        )
        result = response["message"]["content"]
        return json.loads(result)
    except json.JSONDecodeError:
        return {"links": []}



def create_brochure(company_name, url):
    website = Website(url)
    links = get_links(url)


    content = f"Landing page:\n{website.get_contents()}"
    for link in links.get("links", []):
        linked_page = Website(link["url"])
        content += f"\n\n{link['type']}\n{linked_page.get_contents()}"


    system_prompt = """
    You are an assistant that creates a professional brochure for a company.
    Include details about the company's culture, customers, and career opportunities.
    Respond in markdown format.
    """
    user_prompt = f"Create a brochure for {company_name} using this content:\n{content}"

    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    return response["message"]["content"]



if __name__ == "__main__":
    company_name = "HuggingFace"
    url = "https://huggingface.co"

    brochure = create_brochure(company_name, url)
    print(brochure)  
