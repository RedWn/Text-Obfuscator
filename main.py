from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline
from flask import Flask, request
from docx import Document
from gliner import GLiNER
import io

app = Flask(__name__)
model_NuNER = GLiNER.from_pretrained("numind/NuNerZero")
tokenizer_BNER = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
model_BNER = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
pipeline_BNER = pipeline("ner", model=model_BNER, tokenizer=tokenizer_BNER)


def replacer(mode, start, end):
    match mode:
        case "r":
            replacement = "[REDACTED]"
        case _:
            replacement = "*" * (end - start + 1)
    return replacement


def NuNER(text, mode, labels):
    entities = model_NuNER.predict_entities(text, labels)
    if entities:
        merged = []
        current = entities[0]
        for next_entity in entities[1:]:
            if next_entity["label"] == current["label"] and (
                next_entity["start"] == current["end"] + 1
                or next_entity["start"] == current["end"]
            ):
                current["text"] = text[current["start"] : next_entity["end"]].strip()
                current["end"] = next_entity["end"]
            else:
                merged.append(current)
                current = next_entity
        merged.append(current)
        temp = text[: merged[0]["start"]]
        for i in range(len(merged)):
            temp += replacer(mode, merged[i]["start"], merged[i]["end"])
            if i + 1 < len(merged):
                temp += text[merged[i]["end"] : merged[i + 1]["start"]]
            else:
                temp += text[merged[i]["end"] :]
        return temp
    return text


def BNER(text, mode):
    ner_results = pipeline_BNER(text)
    if ner_results:
        merged = []
        current_entity = None
        for entity in ner_results:
            if entity["entity"].startswith("B-"):
                if (
                    current_entity is not None
                    and entity["start"] != current_entity["end"]
                ):
                    merged.append(current_entity)
                if (
                    current_entity is not None
                    and entity["start"] == current_entity["end"]
                ):
                    current_entity["end"] = entity["end"]
                else:
                    current_entity = {
                        "label": entity["entity"][2:],
                        "start": entity["start"],
                        "end": entity["end"],
                    }
            elif entity["entity"].startswith("I-") and current_entity is not None:
                current_entity["end"] = entity["end"]

        if current_entity is not None:
            merged.append(current_entity)

        temp = text[: merged[0]["start"]]
        for i in range(len(merged)):
            temp += replacer(mode, merged[i]["start"], merged[i]["end"])
            if i + 1 < len(merged):
                temp += text[merged[i]["end"] : merged[i + 1]["start"]]
            else:
                temp += text[merged[i]["end"] :]
        return temp
    return text


@app.route("/upload", methods=["POST"])
def upload_file():
    """Endpoint to handle file upload and print content to stdout"""
    labels = ["organization", "location", "person"]
    mode = "*"
    useBNER = True
    file = request.files["file"]
    if request.form:
        if request.form.get("labels"):
            labels = [l.strip().lower() for l in request.form.get("labels").split(",")]
            useBNER = False
        if request.form.get("keep_length") == "0":
            mode = "r"

    if "file" not in request.files:
        print("ERROR: No file provided in request")
        return "No file provided", 400

    if file.filename == "":
        print("ERROR: No file selected")
        return "No file selected", 400

    if not file.filename.lower().endswith(".docx"):
        print(f"ERROR: File must be a .docx file. Received: {file.filename}")
        return "File must be a .docx file", 400

    # Read and extract text from DOCX
    doc = Document(io.BytesIO(file.read()))

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():  # Skip empty paragraphs
            if useBNER:
                print("Using BNER")
                paragraph.text = BNER(paragraph.text, mode)
            else:
                print("Using NuNER")
                paragraph.text = NuNER(paragraph.text, mode, labels)

    output = io.BytesIO()
    doc.save(output)
    output.seek(0)

    return (
        output.read(),
        200,
        {
            "Content-Type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "Content-Disposition": f"attachment; filename=obfuscated_{file.filename}",
        },
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
