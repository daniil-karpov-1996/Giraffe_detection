from __future__ import annotations

import os
from typing import Any, Dict, List

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def make_excel(history: List[Dict[str, Any]], out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    df = pd.DataFrame(history)
    # немного упорядочим колонки, если есть
    cols_order = [c for c in ["ts", "filename", "giraffes", "conf_thres", "iou_thres", "result_path"] if c in df.columns]
    other = [c for c in df.columns if c not in cols_order]
    df = df[cols_order + other] if cols_order else df

    df.to_excel(out_path, index=False)
    return out_path


def make_pdf(history: List[Dict[str, Any]], out_path: str, title: str = "Отчет: учет жирафов") -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    c = canvas.Canvas(out_path, pagesize=A4)
    width, height = A4

    y = height - 50
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, title)
    y -= 30

    c.setFont("Helvetica", 10)
    c.drawString(40, y, f"Всего обработок: {len(history)}")
    y -= 20

    # простая табличка текстом (без сложной верстки)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(40, y, "Дата/время")
    c.drawString(170, y, "Файл")
    c.drawString(360, y, "Жирафов")
    y -= 15
    c.setFont("Helvetica", 9)

    for rec in history[:35]:  # 1 страница, чтобы не усложнять
        ts = str(rec.get("ts", ""))
        fn = str(rec.get("filename", ""))
        g = str(rec.get("giraffes", ""))
        fn_short = fn if len(fn) <= 25 else (fn[:22] + "...")
        c.drawString(40, y, ts)
        c.drawString(170, y, fn_short)
        c.drawString(360, y, g)
        y -= 12
        if y < 60:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 9)

    c.save()
    return out_path
