from __future__ import annotations

import os
import uuid
import tempfile
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from yolo_infer import YoloGiraffeCounter
from storage import append_history, load_history, ensure_dir, now_iso
from reports import make_excel, make_pdf
from video_utils import process_video_file


APP_TITLE = "Учет жирафов в зоопарке (YOLOv8 + Streamlit)"

HISTORY_PATH = os.path.join("data", "history.json")
OUT_DIR = "outputs"


def draw_boxes_image(image_bgr: np.ndarray, dets, show_conf: bool = True) -> np.ndarray:
    out = image_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = d.xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if show_conf:
            label = f"giraffe {d.conf:.2f}"
            cv2.putText(out, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out


def save_result_image(image_bgr: np.ndarray) -> str:
    ensure_dir(OUT_DIR)
    fname = f"result_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    path = os.path.join(OUT_DIR, fname)
    cv2.imwrite(path, image_bgr)
    return path


def save_uploaded_to_temp(uploaded) -> str:
    # Streamlit uploaded file -> temp file on disk (для OpenCV VideoCapture)
    suffix = os.path.splitext(uploaded.name)[1].lower() or ".mp4"
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    with open(path, "wb") as f:
        f.write(uploaded.getbuffer())
    return path


@st.cache_resource
def get_model(model_name: str):
    return YoloGiraffeCounter(model_name=model_name)


def sidebar_exports():
    st.divider()
    st.subheader("Экспорт")
    if st.button("Скачать Excel по истории"):
        hist = load_history(HISTORY_PATH)
        out_xlsx = os.path.join(OUT_DIR, "history.xlsx")
        make_excel(hist, out_xlsx)
        with open(out_xlsx, "rb") as f:
            st.download_button("Download history.xlsx", data=f, file_name="history.xlsx")

    if st.button("Скачать PDF-отчет по истории"):
        hist = load_history(HISTORY_PATH)
        out_pdf = os.path.join(OUT_DIR, "report.pdf")
        make_pdf(hist, out_pdf, title="Отчет: учет жирафов в зоопарке")
        with open(out_pdf, "rb") as f:
            st.download_button("Download report.pdf", data=f, file_name="report.pdf")


def main():
    st.set_page_config(page_title="Giraffe Counter", layout="wide")
    st.title(APP_TITLE)

    with st.sidebar:
        st.header("Настройки")
        model_name = st.selectbox("Модель", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
        conf_thres = st.slider("Confidence", 0.05, 0.90, 0.25, 0.05)
        iou_thres = st.slider("IoU", 0.10, 0.90, 0.45, 0.05)
        show_conf = st.checkbox("Показывать confidence на боксах", value=True)

        sidebar_exports()

    model = get_model(model_name)

    tab_img, tab_vid = st.tabs(["Изображение", "Видео"])

    # ---------- IMAGE TAB ----------
    with tab_img:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Загрузка изображения")
            uploaded = st.file_uploader("Выбери изображение (jpg/png)", type=["jpg", "jpeg", "png"], key="img_upl")
            run = st.button("Запустить обработку изображения", type="primary", use_container_width=True, key="run_img")

        with col2:
            st.subheader("История (последние 10)")
            hist = load_history(HISTORY_PATH)[:10]
            if hist:
                st.dataframe(hist, use_container_width=True)
            else:
                st.info("История пустая — обработай первое изображение/видео.")

        if uploaded and run:
            pil = Image.open(uploaded).convert("RGB")
            image_rgb = np.array(pil)

            dets = model.detect_giraffes(image_rgb=image_rgb, conf_thres=conf_thres, iou_thres=iou_thres)

            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            vis_bgr = draw_boxes_image(image_bgr, dets, show_conf=show_conf)
            vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)

            st.success(f"Найдено жирафов: {len(dets)}")
            st.image(vis_rgb, caption="Результат детекции", width=900)

            result_path = save_result_image(vis_bgr)

            record = {
                "ts": now_iso(),
                "type": "image",
                "filename": uploaded.name,
                "giraffes": len(dets),
                "conf_thres": conf_thres,
                "iou_thres": iou_thres,
                "result_path": result_path,
            }
            append_history(HISTORY_PATH, record)
            st.caption(f"Сохранено: {result_path}")

    # ---------- VIDEO TAB ----------
    with tab_vid:
        st.subheader("Загрузка видео и обработка")
        colA, colB = st.columns([1, 1])

        with colA:
            uploaded_v = st.file_uploader("Выбери видео (mp4/avi/mov)", type=["mp4", "avi", "mov", "mkv"], key="vid_upl")

            frame_step = st.slider("Шаг по кадрам (детектить каждый N-й кадр)", 1, 10, 3, 1)
            max_frames = st.number_input(
                "Максимум обработанных (infer) кадров",
                min_value=50,
                max_value=5000,
                value=600,
                step=50,
            )

            run_v = st.button("Запустить обработку видео", type="primary", use_container_width=True, key="run_vid")

        with colB:
            st.markdown(
                """
**Как работает видео-режим:**
- Видео пишется целиком в выходной файл.
- Детекция запускается **каждый N-й кадр** (быстрее).
- На промежуточных кадрах отображаются **последние найденные боксы**.
                """
            )

        if uploaded_v and run_v:
            with st.spinner("Готовлю видео и запускаю обработку..."):
                in_tmp = save_uploaded_to_temp(uploaded_v)

                ensure_dir(OUT_DIR)
                out_name = f"video_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.mp4"
                out_path = os.path.join(OUT_DIR, out_name)

                out_path, stats = process_video_file(
                    model=model,
                    in_path=in_tmp,
                    out_path=out_path,
                    conf_thres=conf_thres,
                    iou_thres=iou_thres,
                    frame_step=int(frame_step),
                    max_frames=int(max_frames),
                    show_conf=show_conf,
                )

            # показываем статистику
            st.success("Видео обработано!")
            st.write(
                {
                    "frames_processed(infer)": stats.frames_processed,
                    "resolution": f"{stats.width}x{stats.height}",
                    "fps": stats.fps_in,
                    "max_giraffes": stats.max_giraffes,
                    "avg_giraffes": round(stats.avg_giraffes, 3),
                    "sum_counts": stats.total_giraffes_sum,
                }
            )

            # показываем видео и даём скачать
            st.video(out_path)
            with open(out_path, "rb") as f:
                st.download_button(
                    "Скачать аннотированное видео",
                    data=f,
                    file_name=os.path.basename(out_path),
                    mime="video/mp4",
                )

            record = {
                "ts": now_iso(),
                "type": "video",
                "filename": uploaded_v.name,
                "conf_thres": conf_thres,
                "iou_thres": iou_thres,
                "frame_step": int(frame_step),
                "max_frames": int(max_frames),
                "frames_processed": stats.frames_processed,
                "max_giraffes": stats.max_giraffes,
                "avg_giraffes": float(stats.avg_giraffes),
                "sum_counts": stats.total_giraffes_sum,
                "result_path": out_path,
            }
            append_history(HISTORY_PATH, record)

            # почистим временный файл
            try:
                os.remove(in_tmp)
            except Exception:
                pass


if __name__ == "__main__":
    main()
