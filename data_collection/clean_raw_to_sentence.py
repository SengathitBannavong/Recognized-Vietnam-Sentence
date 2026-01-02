import os
import re

# path
BASE_DIR = os.path.dirname(os.path.realpath(__file__))
input_file = os.path.join(BASE_DIR, "text/rawtext.txt")
output_file = os.path.join(BASE_DIR, "text/vn_train.txt")

# Character
VIETNAMESE_CHARS = (
    "0123456789"
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "áàạảãâấầậẩẫăắằặẳẵ"
    "óòọỏõôốồộổỗơớờợởỡ"
    "éèẹẻẽêếềệểễ"
    "úùụủũưứừựửữ"
    "íìịỉĩ"
    "ýỳỵỷỹ"
    "đ"
    "ÁÀẠẢÃÂẤẦẬẨẪĂẮẰẶẲẴ"
    "ÓÒỌỎÕÔỐỒỘỔỖƠỚỜỢỞỠ"
    "ÉÈẸẺẼÊẾỀỆỂỄ"
    "ÚÙỤỦŨƯỨỪỰỬỮ"
    "ÍÌỊỈĨ"
    "ÝỲỴỶỸ"
    "Đ"
    " "
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)

# SIZE
MAX_LENGTH = 50
MIN_LENGTH = 5

def filter_vietnamese(text):
    return ''.join(char for char in text if char in VIETNAMESE_CHARS)

def split_into_short_sentences(text, max_length=MAX_LENGTH):
    sentences = []
    parts = re.split(r'[.!?;:]', text)
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
            
        if len(part) <= max_length:
            if len(part) >= MIN_LENGTH:
                sentences.append(part)
        else:
            words = part.split()
            current_sentence = ""
            
            for word in words:
                if len(current_sentence) + len(word) + 1 <= max_length:
                    if current_sentence:
                        current_sentence += " " + word
                    else:
                        current_sentence = word
                else:
                    if len(current_sentence) >= MIN_LENGTH:
                        sentences.append(current_sentence)
                    current_sentence = word
            if current_sentence and len(current_sentence) >= MIN_LENGTH:
                sentences.append(current_sentence)
    return sentences

def process_file(input_path, output_path):
    all_sentences = []

    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    print(f"Read {len(lines)} line")
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        filtered = filter_vietnamese(line)
        filtered = re.sub(r'\s+', ' ', filtered).strip()
        
        if filtered:
            short_sentences = split_into_short_sentences(filtered)
            all_sentences.extend(short_sentences)
    
    unique_sentences = list(dict.fromkeys(all_sentences))
    
    print(f"Got All Sentence {len(unique_sentences)} line")
    
    with open(output_path, "w", encoding="utf-8") as f:
        for sentence in unique_sentences:
            f.write(sentence + "\n")
    
    print(f"Completed Saved To: {output_path}")

if __name__ == "__main__":
    process_file(input_file, output_file)