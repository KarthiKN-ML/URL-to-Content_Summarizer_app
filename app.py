import validators, streamlit as st
from langchain_classic.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
import os
from dotenv import load_dotenv

load_dotenv()
langchain_key = os.getenv("LANGCHAIN_API_KEY","")
if langchain_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = langchain_key
    os.environ["LANGCHAIN_PROJECT"] = "URL to Content Generator"
# Streamlit app
st.set_page_config(page_title="URL TO CONTENT",page_icon='📑')
st.title("URL to Content Generator")
st.subheader("Summarize URL")
st.write("The provided url must be a Youtube or Website url.")

with st.sidebar:
    api_key = st.text_input("Enter the GORQ API key",type='password')

generic_url = st.text_input('Enter the url to generate the content',label_visibility="collapsed")

prompt_temp = """
provide the summary of the following content in 300 word:
content:{text}
"""
prompt = PromptTemplate(template=prompt_temp,input_variables=['text'])

if st.button("Generate the content"):
    if not api_key.strip() or not generic_url.strip():
        st.error("Provide the required inputs.")
    elif not validators.url(generic_url.strip()):
        st.error("Please provide the valid url.")
    else:
        try:
            with st.spinner("Waiting..."):
                llm = ChatGroq(groq_api_key = api_key, model = "openai/gpt-oss-120b")
                if "youtube.com" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(generic_url,add_video_info = False)
                else:
                    loader = UnstructuredURLLoader(urls=[generic_url],ssl_verify=False,
                                                 headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"})

                docs = loader.load()

                chain = load_summarize_chain(llm, chain_type='stuff',prompt=prompt)
                output = chain.run(docs)

                st.success(output)

        except Exception as e:
            st.exception(f"Exception:{e}")