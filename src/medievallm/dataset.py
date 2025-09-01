import os
import re

import pandas as pd
from unidecode import unidecode

# # Input folder where book folders live
# DATA_DIR = "../../data/shakespeare"
# OUTPUT_FILE = "../../data/dialogs.txt"


def format_dialog(
    speaker: str,
    text: str,
    bos_token: str = "",
    eos_token: str = "",
    speaker_start: str = "",
    speaker_end: str = "",
    dialog_start: str = "",
    dialog_end: str = "",
) -> str:
    """
    Format a dialog into the LM training template.
    """
    # Replace newlines inside text, strip extra spaces
    text = unidecode(re.sub(r"\d+", "", text.replace("\n", " ")).strip())
    speaker = unidecode(re.sub(r"\d+", "", speaker).strip())
    formatted = f"{bos_token}{speaker_start}{speaker}{speaker_end}:\n{dialog_start}{text}{dialog_end}{eos_token}\n\n"

    return formatted


def build_dataset(
    data_dir: str,
    output_file: str,
    bos_token: str = "",
    eos_token: str = "",
    speaker_start: str = "",
    speaker_end: str = "",
    dialog_start: str = "",
    dialog_end: str = "",
):
    lines = []

    for book in os.listdir(data_dir):
        book_path = os.path.join(data_dir, book)
        if not os.path.isdir(book_path):
            continue

        for chapter_file in os.listdir(book_path):
            if not chapter_file.endswith(".csv"):
                continue

            chapter_path = os.path.join(book_path, chapter_file)
            df = pd.read_csv(chapter_path)

            for _, row in df.iterrows():
                speaker = str(row.get("speaker", "")).strip()
                original_text = str(row.get("original_text", "")).strip()

                if not speaker or not original_text:
                    continue

                line = format_dialog(
                    speaker,
                    original_text,
                    bos_token,
                    eos_token,
                    speaker_start,
                    speaker_end,
                    dialog_start,
                    dialog_end,
                )
                lines.append(line)

    # Save all dialogs into one text file
    with open(output_file, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    print(f"Dataset written to {output_file} with {len(lines)} lines.")


# Run
# build_dataset(DATA_DIR, OUTPUT_FILE)
