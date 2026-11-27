import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from src.config import MODEL_NAME, BATCH_SIZE


def extract_metadata(series: pd.Series) -> pd.DataFrame:
    rows = []
    url_pattern = re.compile(
        r"(https?://\S+|www\.\S+|bit\.ly/\S+|s\.id/\S+)", re.IGNORECASE
    )
    phone_pattern = re.compile(r"(\+62|62|08)\d{8,12}")
    money_pattern = re.compile(
        r"(rp\.?\s?\d+|idr\s?\d+|\$\d+|juta|ribu|hadiah|saldo|dana)", re.IGNORECASE
    )

    for text in series.fillna("").astype(str):
        msg_len = len(text)
        words = text.split()
        word_count = len(words)
        avg_word_len = (
            (sum(len(w) for w in words) / word_count) if word_count > 0 else 0.0
        )
        urls = url_pattern.findall(text)
        url_count = len(urls)
        digit_ratio = (
            (sum(c.isdigit() for c in text) / msg_len) if msg_len > 0 else 0.0
        )
        upper_ratio = (
            (sum(c.isupper() for c in text) / msg_len) if msg_len > 0 else 0.0
        )

        rows.append(
            {
                "message_length": msg_len,
                "word_count": word_count,
                "avg_word_length": avg_word_len,
                "url_count": url_count,
                "digit_ratio": digit_ratio,
                "uppercase_ratio": upper_ratio,
                "exclamation_count": text.count("!"),
                "question_count": text.count("?"),
                "has_url": int(url_count > 0),
                "has_apk_flag": int(".apk" in text.lower()),
                "has_pdf_flag": int(".pdf" in text.lower()),
                "has_phone_number": int(bool(phone_pattern.search(text))),
                "has_money_mention": int(bool(money_pattern.search(text))),
            }
        )
    return pd.DataFrame(rows)


def extract_indobert(texts, model_name=MODEL_NAME, batch_size=BATCH_SIZE) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Ekstraksi IndoBERT menggunakan: {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            mask = (
                enc["attention_mask"]
                .unsqueeze(-1)
                .expand(out.last_hidden_state.size())
                .float()
            )
            pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(
                mask.sum(1), min=1e-9
            )
            embeddings.append(pooled.cpu().numpy())

            if (i // batch_size + 1) % 20 == 0:
                print(
                    f"  Proses batch {i // batch_size + 1} / {(len(texts) - 1) // batch_size + 1}"
                )

    emb_matrix = np.vstack(embeddings)
    cols = [f"emb_{i}" for i in range(emb_matrix.shape[1])]
    return pd.DataFrame(emb_matrix, columns=cols)