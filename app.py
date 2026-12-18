import hashlib
import io
from datetime import datetime

import pandas as pd
import streamlit as st
import torch
from transformers import pipeline

# Keep CPU memory/thread usage modest on small hosting instances.
torch.set_num_threads(1)


# ============================================================
# 0. Streamlit configuration
# ============================================================
st.set_page_config(
    page_title="Sentiment Analysis | CSV",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_NAME = "firstmetis/Wisesight_finetune"
LABEL_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive",
    "NEGATIVE": "Negative",
    "NEUTRAL": "Neutral",
    "POSITIVE": "Positive",
}
SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]


# ============================================================
# 1. Load sentiment model once and reuse it
# ============================================================
@st.cache_resource(show_spinner="กำลังโหลดโมเดล Sentiment Analysis...")
def load_model():
    return pipeline("sentiment-analysis", model=MODEL_NAME)


def read_csv_file(uploaded_file):
    """Read common Thai/Unicode CSV encodings without modifying source data."""
    file_bytes = uploaded_file.getvalue()
    errors = []

    for encoding in ("utf-8-sig", "utf-8", "cp874", "tis-620"):
        try:
            frame = pd.read_csv(
                io.BytesIO(file_bytes),
                encoding=encoding,
                sep=None,
                engine="python",
            )
            if frame.empty and len(frame.columns) == 0:
                raise ValueError("ไม่พบคอลัมน์ในไฟล์ CSV")
            return frame, encoding
        except Exception as exc:
            errors.append(f"{encoding}: {exc}")

    raise ValueError(
        "ไม่สามารถอ่านไฟล์ CSV ได้ กรุณาบันทึกไฟล์เป็น UTF-8 หรือ UTF-8 with BOM "
        "แล้วลองอัปโหลดอีกครั้ง\n" + "\n".join(errors[-2:])
    )


def suggest_text_column(frame):
    """Suggest a likely text column, preferring common CSV header names."""
    preferred_names = [
        "comment", "ความคิดเห็น", "text", "ข้อความ", "message",
        "content", "comment_text", "review", "feedback", "detail",
    ]
    columns_by_normalized_name = {
        str(column).strip().casefold(): column for column in frame.columns
    }

    for name in preferred_names:
        if name.casefold() in columns_by_normalized_name:
            return columns_by_normalized_name[name.casefold()]

    text_columns = [
        column for column in frame.columns
        if pd.api.types.is_object_dtype(frame[column])
        or pd.api.types.is_string_dtype(frame[column])
    ]
    return text_columns[0] if text_columns else frame.columns[0]


def normalize_text(value):
    """Convert a cell into model input while preserving internal line breaks."""
    if pd.isna(value):
        return ""
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def analyze_texts(frame, text_column, batch_size, progress_bar, status_text):
    """Run inference in chunks to avoid sending a large CSV in one request."""
    model = load_model()
    result_frame = frame.copy()

    normalized_texts = [normalize_text(value) for value in result_frame[text_column].tolist()]
    valid_positions = [index for index, text in enumerate(normalized_texts) if text]
    valid_texts = [normalized_texts[index] for index in valid_positions]

    sentiments = ["ไม่มีข้อความ"] * len(result_frame)
    confidence_scores = [None] * len(result_frame)

    if valid_texts:
        chunk_size = max(batch_size * 8, batch_size)
        completed = 0
        total = len(valid_texts)

        for start in range(0, total, chunk_size):
            chunk = valid_texts[start:start + chunk_size]
            predictions = model(
                chunk,
                truncation=True,
                batch_size=batch_size,
            )

            for offset, prediction in enumerate(predictions):
                original_position = valid_positions[start + offset]
                raw_label = str(prediction.get("label", "Unknown"))
                normalized_label = raw_label.upper()
                sentiments[original_position] = LABEL_MAP.get(
                    normalized_label,
                    LABEL_MAP.get(raw_label, raw_label),
                )
                score = prediction.get("score")
                confidence_scores[original_position] = (
                    round(float(score), 4) if score is not None else None
                )

            completed += len(chunk)
            progress_bar.progress(completed / total)
            status_text.write(f"วิเคราะห์แล้ว {completed:,} / {total:,} รายการ")
    else:
        progress_bar.progress(1.0)
        status_text.write("ไม่พบข้อความที่สามารถนำไปวิเคราะห์ได้")

    result_frame["sentiment"] = sentiments
    result_frame["confidence_score"] = confidence_scores
    return result_frame, len(valid_texts)


def make_csv_download(frame):
    return frame.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


# ============================================================
# 2. App header and sidebar
# ============================================================
with st.sidebar:
    st.title("✨ Sentiment AI")
    st.markdown(
        "อัปโหลดไฟล์ CSV เพื่อวิเคราะห์ความรู้สึกของข้อความ "
        "ด้วยโมเดลภาษาไทย Wisesight ที่ใช้อยู่เดิม"
    )
    st.divider()
    st.caption(f"Model: `{MODEL_NAME}`")
    st.caption("รองรับ CSV ภาษาไทย UTF-8, UTF-8 BOM, CP874 และ TIS-620")

st.title("✨ Sentiment Analysis")
st.markdown(
    "อัปโหลด CSV เลือกคอลัมน์ข้อความ แล้ววิเคราะห์ความรู้สึก "
    "Positive / Neutral / Negative พร้อมดาวน์โหลดผลลัพธ์"
)


# ============================================================
# 3. Upload and inspect CSV
# ============================================================
uploaded_file = st.file_uploader(
    "📂 เลือกไฟล์ CSV ที่ต้องการวิเคราะห์",
    type=["csv"],
    accept_multiple_files=False,
    help="ไฟล์ต้องมีคอลัมน์ข้อความอย่างน้อย 1 คอลัมน์",
)

if uploaded_file is None:
    st.info("เริ่มต้นโดยอัปโหลดไฟล์ CSV ของคุณ")
    st.stop()

try:
    source_df, detected_encoding = read_csv_file(uploaded_file)
except Exception as exc:
    st.error(str(exc))
    st.stop()

if source_df.empty:
    st.warning("ไฟล์ CSV ไม่มีข้อมูล")
    st.stop()

if len(source_df.columns) == 0:
    st.error("ไม่พบคอลัมน์ในไฟล์ CSV")
    st.stop()

file_signature = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

st.success(
    f"อ่านไฟล์สำเร็จ: **{uploaded_file.name}** · "
    f"{len(source_df):,} แถว · {len(source_df.columns):,} คอลัมน์ · "
    f"Encoding: {detected_encoding}"
)

with st.expander("👀 ตัวอย่างข้อมูลจาก CSV", expanded=True):
    st.dataframe(source_df.head(10), use_container_width=True, hide_index=False)


# ============================================================
# 4. Select text column and inference settings
# ============================================================
st.subheader("ตั้งค่าการวิเคราะห์")
column_names = list(source_df.columns)
default_column = suggest_text_column(source_df)
default_index = column_names.index(default_column)

text_column = st.selectbox(
    "เลือกคอลัมน์ที่เก็บข้อความสำหรับวิเคราะห์",
    options=column_names,
    index=default_index,
    format_func=lambda value: str(value),
)

col1, col2 = st.columns([1, 2])
with col1:
    batch_size = st.selectbox(
        "Inference Batch Size",
        options=[1, 2, 4],
        index=1,
        help="ถ้า RAM/VRAM ไม่เพียงพอ ให้ลด Batch Size ลง",
    )
with col2:
    st.caption(
        "ระบบจะเก็บทุกคอลัมน์เดิมไว้ และเพิ่ม `sentiment` กับ "
        "`confidence_score` ในผลลัพธ์ โดยแถวที่ไม่มีข้อความจะไม่ถูกส่งเข้าโมเดล"
    )

analyze_button = st.button(
    "🚀 วิเคราะห์ Sentiment",
    type="primary",
    use_container_width=True,
)

result_key = "csv_sentiment_result"
meta_key = "csv_sentiment_meta"

if analyze_button:
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    try:
        with st.spinner("กำลังวิเคราะห์ข้อความด้วย Wisesight..."):
            analyzed_df, analyzed_count = analyze_texts(
                source_df,
                text_column,
                batch_size,
                progress_bar,
                status_text,
            )

        st.session_state[result_key] = analyzed_df
        st.session_state[meta_key] = {
            "signature": file_signature,
            "text_column": text_column,
            "analyzed_count": analyzed_count,
            "filename": uploaded_file.name,
        }
        status_text.success(f"วิเคราะห์เสร็จสิ้น {analyzed_count:,} รายการ")
    except Exception as exc:
        st.session_state.pop(result_key, None)
        st.session_state.pop(meta_key, None)
        st.error(
            "เกิดข้อผิดพลาดระหว่างวิเคราะห์ กรุณาตรวจสอบการติดตั้งโมเดล "
            f"หรือทรัพยากรเครื่อง\n\nรายละเอียด: {exc}"
        )


# ============================================================
# 5. Results dashboard and CSV export
# ============================================================
meta = st.session_state.get(meta_key)
result_df = st.session_state.get(result_key)

if (
    result_df is not None
    and meta is not None
    and meta.get("signature") == file_signature
    and meta.get("text_column") == text_column
):
    st.divider()
    st.subheader("📊 ผลการวิเคราะห์ Sentiment")

    sentiment_counts = result_df["sentiment"].value_counts()
    positive_count = int(sentiment_counts.get("Positive", 0))
    neutral_count = int(sentiment_counts.get("Neutral", 0))
    negative_count = int(sentiment_counts.get("Negative", 0))
    empty_count = int(sentiment_counts.get("ไม่มีข้อความ", 0))
    analyzed_count = meta.get("analyzed_count", 0)

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("💬 ข้อความทั้งหมด", f"{len(result_df):,}")
    metric2.metric("🟢 Positive", f"{positive_count:,}")
    metric3.metric("🟡 Neutral", f"{neutral_count:,}")
    metric4.metric("🔴 Negative", f"{negative_count:,}")

    if empty_count:
        st.caption(f"มี {empty_count:,} แถวที่ไม่มีข้อความ จึงไม่ได้ส่งเข้าโมเดล")

    chart_df = pd.DataFrame(
        {"จำนวนข้อความ": [positive_count, neutral_count, negative_count]},
        index=SENTIMENT_ORDER,
    )
    st.markdown("#### สัดส่วนความรู้สึก")
    st.bar_chart(chart_df, use_container_width=True)

    scored_values = pd.to_numeric(result_df["confidence_score"], errors="coerce").dropna()
    if not scored_values.empty:
        st.metric("ค่า Confidence เฉลี่ย", f"{scored_values.mean():.2%}")

    with st.expander("📄 ดูผลการวิเคราะห์ทั้งหมด", expanded=True):
        st.dataframe(result_df, use_container_width=True, hide_index=True)

    output_filename = (
        f"Sentiment_Result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    st.download_button(
        label="📥 ดาวน์โหลดผลวิเคราะห์ CSV",
        data=make_csv_download(result_df),
        file_name=output_filename,
        mime="text/csv",
        use_container_width=True,
        type="primary",
    )
