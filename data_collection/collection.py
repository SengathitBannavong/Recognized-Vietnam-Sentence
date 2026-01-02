import wikipediaapi
import re

wiki = wikipediaapi.Wikipedia(
    user_agent='MyOCRProject/1.0',
    language='vi' 
)

topics = [
    # --- Khoa học tự nhiên ---
    "Toán học", "Đại số", "Hình học", "Vi tích phân", "Thống kê",
    "Vật lý", "Cơ học", "Điện từ học", "Quang học", "Vật lý lượng tử", "Thuyết tương đối",
    "Hóa học", "Hóa hữu cơ", "Hóa vô cơ", "Nguyên tố hóa học",
    "Sinh học", "Di truyền học", "Vi sinh vật học", "Động vật học", "Thực vật học",
    "Thiên văn học", "Hệ Mặt Trời", "Sao", "Thiên hà", "Vũ trụ học",
    
    # --- Công nghệ & Kỹ thuật ---
    "Khoa học máy tính", "Lập trình", "Thuật toán", "Cấu trúc dữ liệu", "Hệ điều hành",
    "Trí tuệ nhân tạo", "Học máy", "Blockchain", "An ninh mạng", "Internet",
    "Điện tử", "Viễn thông", "Robot", "Công nghệ nano",
    "Kỹ thuật cơ khí", "Kỹ thuật xây dựng", "Hàng không vũ trụ", "Ô tô",
    
    # --- Thế giới & Địa lý Quốc tế ---
    "Châu Á", "Châu Âu", "Châu Mỹ", "Châu Phi", "Châu Đại Dương",
    "Trung Quốc", "Nhật Bản", "Hàn Quốc", "Hoa Kỳ", "Anh", "Pháp", "Đức", "Nga",
    "Đại dương", "Khí hậu", "Biến đổi khí hậu", "Rừng mưa nhiệt đới", "Sa mạc",
    
    # --- Lịch sử & Xã hội Thế giới ---
    "Lịch sử thế giới", "Chiến tranh thế giới thứ nhất", "Chiến tranh thế giới thứ hai",
    "Chiến tranh Lạnh", "Cách mạng công nghiệp", "La Mã cổ đại", "Hy Lạp cổ đại", "Ai Cập cổ đại",
    "Triết học", "Tâm lý học", "Kinh tế học", "Tài chính", "Marketing",
    
    # --- Văn hóa & Giải trí Quốc tế ---
    "Điện ảnh Hollywood", "Anime", "Manga", "K-pop", "Nhạc cổ điển", "Nhạc Rock", "Nhạc Pop",
    "Bóng đá thế giới", "World Cup", "NBA", "Olympic", "Tennis", "Cờ vua"
]

val_topics = [
    # --- Địa danh chi tiết Việt Nam (Rất nhiều bài viết về xã, phường) ---
    "Tỉnh Việt Nam", "Thành phố Việt Nam", "Huyện Việt Nam", "Xã Việt Nam",
    "Hà Nội", "Thành phố Hồ Chí Minh", "Đà Nẵng", "Cần Thơ", "Hải Phòng",
    "Tây Bắc Bộ", "Đông Bắc Bộ", "Đồng bằng sông Hồng", "Bắc Trung Bộ", 
    "Duyên hải Nam Trung Bộ", "Tây Nguyên", "Đông Nam Bộ", "Đồng bằng sông Cửu Long",
    "Hoàng Sa", "Trường Sa",
    
    # --- Lịch sử & Quân sự Việt Nam ---
    "Lịch sử Việt Nam", "Vua Việt Nam", "Nhà Lý", "Nhà Trần", "Nhà Lê", "Nhà Nguyễn",
    "Chiến tranh Việt Nam", "Chiến tranh Đông Dương", "Quân đội nhân dân Việt Nam",
    "Anh hùng lực lượng vũ trang nhân dân",
    
    # --- Văn hóa & Đời sống Việt Nam ---
    "Văn hóa Việt Nam", "Ẩm thực Việt Nam", "Món ăn Việt Nam", "Lễ hội Việt Nam",
    "Trang phục Việt Nam", "Áo dài", "Dân tộc Việt Nam", "Tôn giáo tại Việt Nam",
    "Phật giáo Việt Nam", "Công giáo tại Việt Nam", "Cao Đài", "Hòa Hảo",
    
    # --- Văn học & Nghệ thuật Việt Nam ---
    "Văn học Việt Nam", "Truyện Kiều", "Nhà văn Việt Nam", "Nhà thơ Việt Nam",
    "Ca dao", "Tục ngữ", "Cải lương", "Chèo", "Tuồng", "Nhạc trẻ Việt Nam",
    "Phim truyền hình Việt Nam", "Diễn viên Việt Nam", "Ca sĩ Việt Nam",
    
    # --- Pháp luật & Thể chế ---
    "Hiến pháp Việt Nam", "Luật pháp Việt Nam", "Chính phủ Việt Nam", 
    "Đảng Cộng sản Việt Nam", "Huân chương Việt Nam"
]

output_file = "text/rawtext.txt"
  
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

def filter_vietnamese(text):
    return ''.join(char for char in text if char in VIETNAMESE_CHARS)

def is_valid_vietnamese(text, min_ratio=0.8):
    if len(text) == 0:
        return False
    valid_chars = sum(1 for char in text if char in VIETNAMESE_CHARS)
    return (valid_chars / len(text)) >= min_ratio

def clean_text(text):
    lines = text.split('\n')
    clean_lines = []
    for line in lines:
        line = line.strip()
        if len(line) > 20:
            if is_valid_vietnamese(line, 0.8):
                filtered_line = filter_vietnamese(line)
                filtered_line = re.sub(r'\s+', ' ', filtered_line).strip()
                if len(filtered_line) > 20:
                    clean_lines.append(filtered_line)
    return clean_lines

with open(output_file, "w", encoding="utf-8") as f:
    for topic in topics:
        page = wiki.page(topic)
        if page.exists():
            print(f"Loading Topic: {topic}")
            sentences = clean_text(page.text)
            for s in sentences:
                f.write(s + "\n")
        else:
            print(f"Not Found: {topic}")

print(f"Completed save to {output_file}")