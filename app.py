# Fast API
from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
# FastAPI app
app=FastAPI(title=" d(Text)/dx ", description="Text Summarizer using T5", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://d-text-dx.vercel.app"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# model & tokenizer
model=T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer=T5Tokenizer.from_pretrained("./saved_summary_model")

# device
if torch.backends.mps.is_available():
    device=torch.device("mps")
elif torch.cuda.is_available():
    device=torch.device("cuda")
else:
    device=torch.device("cpu")
model.to(device)

# Templating
templates=Jinja2Templates(directory=".")
#Input schema for dialogue => String
class DialogueInput(BaseModel):
    dialogue: str
# Clean data func
def clean_data(text):
    text=re.sub(r"\r\n", " ", text) # Lines
    text=re.sub(r"\s+", " ", text) #Spaces
    text=re.sub(r"<,* ?>", " ", text) #html tags
    return text

# Summarization func
def summarize_dialogue(dialogue :str)-> str:
    dialogue=clean_data(dialogue) # clean
    #tokenize
    inputs=tokenizer(
        dialogue,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    # generate the summary => token ids
    model.to(device)
    targets=model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )

    #token ids convert to summary => decoder
    summary=tokenizer.decode(targets[0], skip_special_tokens=True)
    return summary

#API endpoint
@app.post("/summarize/")
async def summarize(dialogue_input:DialogueInput):
    summary=summarize_dialogue(dialogue_input.dialogue)
    return{"summary": summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request}
    )