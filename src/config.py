"""Application constants, theme color tokens, ML hyperparameters, and stopwords."""

from typing import Dict, Set, Tuple

# Application Identity
APP_TITLE: str = "PlaySent Analytics"
APP_SUBTITLE: str = (
    "Dynamic Google Play Store Review Sentiment Analyzer "
    "using TF-IDF & Multinomial Naive Bayes"
)

# Scraping Mode Limits (PRD Section 4.1)
SIMPLE_MODE_MAX_REVIEWS: int = 50
ADVANCED_MODE_MAX_REVIEWS: int = 1000
DEFAULT_SIMPLE_COUNT: int = 30
DEFAULT_ADVANCED_COUNT: int = 200

# Machine Learning & Pipeline Hyperparameters (PRD Section 8.2 & 8.3)
DEFAULT_RANDOM_STATE: int = 42
TEST_SPLIT_SIZE: float = 0.20
TFIDF_MAX_FEATURES: int = 3000
TFIDF_NGRAM_RANGE: Tuple[int, int] = (1, 2)
MIN_SAMPLES_PER_CLASS: int = 2

# Dual Theme Color Tokens (PRD Section 5.3)
THEME_PALETTES: Dict[str, Dict[str, str]] = {
    "light": {
        "page_bg": "#F8FAFC",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "card_border": "#E2E8F0",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "accent_primary": "#2563EB",
        "positive": "#10B981",
        "negative": "#EF4444",
        "neutral": "#F59E0B",
        "plotly_template": "plotly_white",
        "wordcloud_bg": "#FFFFFF",
    },
    "dark": {
        "page_bg": "#0B0F19",
        "sidebar_bg": "#111827",
        "card_bg": "#151C2C",
        "card_border": "#263147",
        "text_primary": "#F1F5F9",
        "text_secondary": "#94A3B8",
        "accent_primary": "#3B82F6",
        "positive": "#34D399",
        "negative": "#F87171",
        "neutral": "#FBBF24",
        "plotly_template": "plotly_dark",
        "wordcloud_bg": "#151C2C",
    },
}

# Indonesian Stopwords (Negation words like 'tidak', 'gak', 'belum', 'kurang' are preserved)
INDONESIAN_STOPWORDS: Set[str] = {
    "ada", "adalah", "adanya", "adapun", "agak", "agar", "aja", "akan", "aku",
    "amat", "anda", "antar", "antara", "apa", "apabila", "apakah", "apalagi",
    "atas", "atau", "bagai", "bagaimana", "bagi", "bahkan", "bahwa", "baik",
    "banyak", "baru", "bawah", "beberapa", "begini", "begitu", "bekerja",
    "belakang", "bersama", "besar", "betul", "bgt", "banget", "biar", "bila",
    "bilang", "bisa", "boleh", "bro", "buat", "bulan", "cara", "cukup", "cuma",
    "dah", "dalam", "dan", "dapat", "dari", "daripada", "datang", "deh", "dekat",
    "demi", "demikian", "dengan", "depan", "di", "dia", "diberi", "dibuat",
    "didapat", "digunakan", "dikatakan", "dilakukan", "dimana", "diminta",
    "dipakai", "diperlukan", "disini", "dong", "dua", "dulu", "empat", "enggak",
    "entah", "gan", "gini", "gitu", "guna", "hal", "hampir", "hanya", "hari",
    "harus", "hendak", "hingga", "ia", "ialah", "ibu", "ikut", "ingat", "ingin",
    "ini", "itu", "iya", "jadi", "jalan", "jauh", "jawab", "jelas", "jika",
    "juga", "jumlah", "justru", "kabar", "kak", "kalau", "kali", "kalo", "kami",
    "kamu", "kan", "kapan", "karena", "kata", "ke", "kecil", "kedua", "keluar",
    "kembali", "kemudian", "kenapa", "kepada", "ketika", "khusus", "kira",
    "kita", "kok", "krn", "lagi", "lah", "lain", "lainnya", "lalu", "lama",
    "langsung", "lanjut", "lebih", "lewat", "lihat", "lima", "luar", "macam",
    "maka", "makin", "malah", "mampu", "mana", "masa", "masalah", "masih",
    "masing", "mau", "maupun", "melainkan", "melakukan", "melalui", "melihat",
    "memang", "memberi", "membuat", "memiliki", "mempunyai", "menjadi",
    "menurut", "mereka", "merupakan", "meski", "meskipun", "min", "admin",
    "minta", "mirip", "misal", "misalnya", "mulai", "mungkin", "nah", "naik",
    "namun", "nanti", "nih", "nya", "nyata", "ok", "oke", "oleh", "orang",
    "pada", "padahal", "pak", "pakai", "paling", "panjang", "para", "pasti",
    "per", "percuma", "perlu", "pernah", "pertama", "pihak", "pula", "pun",
    "punya", "rasa", "rasanya", "rata", "rupa", "saat", "saja", "saling",
    "sama", "sambil", "sampai", "sana", "sangat", "satu", "saya", "sdh",
    "sebab", "sebagai", "sebagian", "sebaiknya", "sebaliknya", "sebanyak",
    "sebelum", "sebelumnya", "sebenarnya", "sebesar", "sebuah", "secara",
    "sedang", "sedangkan", "sedikit", "segala", "segera", "sehingga", "sejak",
    "sekali", "sekalian", "sekarang", "sekitar", "selain", "selalu", "selama",
    "seluruh", "semakin", "sementara", "sempat", "semua", "sendiri", "seolah",
    "seperti", "sering", "serta", "sesaat", "sesuai", "sesudah", "setelah",
    "setiap", "siapa", "sih", "silakan", "sini", "sis", "soal", "suatu",
    "sudah", "supaya", "tadi", "tahu", "tahun", "tambah", "tampak", "tanpa",
    "tanya", "tapi", "tp", "telah", "tempat", "tengah", "tentang", "tentu",
    "terdapat", "terhadap", "terjadi", "terlalu", "termasuk", "ternyata",
    "tersebut", "terutama", "tetap", "tetapi", "tiap", "tiba", "tiga",
    "tinggal", "tinggi", "toh", "turut", "udah", "udh", "umum", "untuk", "utk",
    "waktu", "walau", "walaupun", "warga", "ya", "yaitu", "yakni", "yang", "yg",
}
# Colloquial Indonesian Slang & Negation Normalization Map
SLANG_NORMALIZATION_MAP: Dict[str, str] = {
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "ndak": "tidak",
    "tdk": "tidak",
    "tak": "tidak",
    "blm": "belum",
    "krg": "kurang",
    "bgt": "banget",
    "lemot": "lambat",
    "lelet": "lambat",
    "error": "rusak",
    "eror": "rusak",
    "bkin": "buat",
    "bikin": "buat",
    "skrg": "sekarang",
    "skg": "sekarang",
    "dgn": "dengan",
    "sm": "sama",
    "tp": "tapi",
    "jd": "jadi",
    "jdi": "jadi",
    "klo": "kalau",
    "kl": "kalau",
    "utk": "untuk",
    "sy": "saya",
    "aku": "saya",
    "gw": "saya",
    "gue": "saya",
    "bgs": "bagus",
    "bgus": "bagus",
    "mntp": "mantap",
    "mantul": "mantap",
    "apk": "aplikasi",
    "app": "aplikasi",
    "apps": "aplikasi",
}