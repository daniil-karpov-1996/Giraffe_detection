from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from yolo_infer import YoloGiraffeCounter, Detection


@dataclass
class VideoStats:
    frames_processed: int
    fps_in: float
    fps_out: float
    width: int
    height: int
    max_giraffes: int
    avg_giraffes: float
    total_giraffes_sum: int  # сумма count по обработанным кадрам


def _draw_boxes_bgr(frame_bgr: np.ndarray, dets: List[Detection], show_conf: bool = True) -> np.ndarray:
    out = frame_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = d.xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if show_conf:
            cv2.putText(
                out,
                f"giraffe {d.conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
    return out


def process_video_file(
    model: YoloGiraffeCounter,
    in_path: str,
    out_path: str,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    frame_step: int = 3,
    max_frames: Optional[int] = 600,
    show_conf: bool = True,
) -> Tuple[str, VideoStats]:
    """
    Обрабатывает видео: берет каждый frame_step-й кадр, запускает детекцию, рисует боксы и пишет выходное видео.
    Кадры, которые пропускаем, можно либо:
      - писать как есть (быстрее), либо
      - не писать (но тогда fps будет "рваным").
    Здесь делаем: пишем ВСЕ кадры, но детектим только каждый N-й. На пропущенных кадрах рисуем последние боксы.
    """

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видео")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Кодек mp4 (на Windows иногда лучше 'mp4v')
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps_in, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Не удалось создать выходной файл видео (VideoWriter)")

    frames_total_written = 0
    frames_processed = 0

    counts: List[int] = []
    last_dets: List[Detection] = []

    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        do_infer = (frame_idx % max(1, frame_step) == 0)

        if do_infer:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            dets = model.detect_giraffes(
                image_rgb=frame_rgb,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
            )
            last_dets = dets
            cnt = len(dets)
            counts.append(cnt)
            frames_processed += 1

        # рисуем последние детекты (для пропущенных кадров будут "последние известные")
        vis = _draw_boxes_bgr(frame_bgr, last_dets, show_conf=show_conf)

        # небольшой оверлей-счетчик
        current_cnt = len(last_dets)
        cv2.putText(
            vis,
            f"giraffes: {current_cnt}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        writer.write(vis)
        frames_total_written += 1

        frame_idx += 1
        if max_frames is not None and frames_processed >= max_frames:
            # Мы ограничиваем по числу обработанных (infer) кадров, а не по общим
            # поэтому продолжаем не надо — остановимся сразу.
            break

    cap.release()
    writer.release()

    if frames_processed == 0:
        stats = VideoStats(
            frames_processed=0,
            fps_in=float(fps_in),
            fps_out=float(fps_in),
            width=width,
            height=height,
            max_giraffes=0,
            avg_giraffes=0.0,
            total_giraffes_sum=0,
        )
        return out_path, stats

    max_g = int(max(counts)) if counts else 0
    avg_g = float(sum(counts) / len(counts)) if counts else 0.0
    sum_g = int(sum(counts)) if counts else 0

    stats = VideoStats(
        frames_processed=frames_processed,
        fps_in=float(fps_in),
        fps_out=float(fps_in),
        width=width,
        height=height,
        max_giraffes=max_g,
        avg_giraffes=avg_g,
        total_giraffes_sum=sum_g,
    )
    return out_path, stats
