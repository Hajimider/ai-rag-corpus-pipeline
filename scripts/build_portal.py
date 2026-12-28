"""Compile sanitized artifacts/portal_snapshot.json into a single-file ECharts portal (portal/index.html)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_SNAPSHOT = Path("artifacts/portal_snapshot.json")
DEFAULT_OUTPUT = Path("portal/index.html")


def sanitize_for_rfc8259(obj: Any) -> Any:
    """Recursively convert NaN and Infinity floats to None (JSON null)."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_for_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_rfc8259(v) for v in obj]
    return obj


def serialize_inline_json(data: Any) -> str:
    """Serialize sanitized object safely for embedding in a <script type='application/json'> block."""
    cleaned = sanitize_for_rfc8259(data)
    raw = json.dumps(cleaned, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ArXiv 语料治理与配对检索评测工作台</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%230F3D3E'/%3E%3Cpath d='M8 22V14h4v8H8zm6 0V9h4v13h-4zm6 0v-5h4v5h-4z' fill='%232DD4BF'/%3E%3Ccircle cx='22' cy='11' r='2.5' fill='%23EA580C'/%3E%3C/svg%3E" />
  <script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
  <style>
    :root {
      --bg-canvas: #F4F7F6;
      --bg-card: #FFFFFF;
      --bg-subtle: #EDF3F1;
      --border: #D8E2DF;
      --border-strong: #BFCFC9;
      --sidebar-bg: #0F3D3E;
      --sidebar-hover: #175254;
      --sidebar-active: rgba(13, 148, 136, 0.28);
      --sidebar-text: #E6F0EE;
      --sidebar-muted: #98B8B5;
      --text-primary: #142A2A;
      --text-secondary: #435B5A;
      --text-muted: #647C7A;
      --teal: #0D9488;
      --teal-soft: #CCFBF1;
      --teal-ink: #0F766E;
      --indigo: #4F46E5;
      --indigo-soft: #E0E7FF;
      --coral: #EA580C;
      --coral-soft: #FFEDD5;
      --amber: #D97706;
      --amber-soft: #FEF3C7;
      --rose: #E11D48;
      --rose-soft: #FFE4E6;
      --sky: #0284C7;
      --sky-soft: #E0F2FE;
      --radius-lg: 14px;
      --radius-md: 10px;
      --radius-sm: 7px;
      --shadow-card: 0 1px 2px rgba(15, 61, 62, 0.04), 0 4px 14px rgba(15, 61, 62, 0.035);
      --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans SC", sans-serif;
      --font-mono: "JetBrains Mono", "SFMono-Regular", "Cascadia Code", "Consolas", monospace;
    }

    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg-canvas);
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }

    .app-shell {
      display: flex;
      min-height: 100vh;
    }

    /* Left compact navigation rail */
    .sidebar {
      width: 248px;
      flex: 0 0 248px;
      background: var(--sidebar-bg);
      color: var(--sidebar-text);
      display: flex;
      flex-direction: column;
      padding: 20px 14px 18px;
      position: sticky;
      top: 0;
      height: 100vh;
      overflow-y: auto;
      border-right: 1px solid #0B2E2F;
    }

    .brand {
      display: flex;
      align-items: flex-start;
      gap: 11px;
      padding: 4px 8px 18px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.11);
      margin-bottom: 16px;
    }
    .brand-mark {
      width: 34px;
      height: 34px;
      border-radius: 9px;
      background: linear-gradient(135deg, #0D9488 0%, #4F46E5 100%);
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
      box-shadow: 0 3px 10px rgba(0, 0, 0, 0.25);
    }
    .brand-title {
      font-size: 14px;
      font-weight: 700;
      letter-spacing: 0.01em;
      color: #FFFFFF;
      line-height: 1.3;
    }
    .brand-sub {
      font-size: 11px;
      color: var(--sidebar-muted);
      font-family: var(--font-mono);
      margin-top: 2px;
    }

    .nav-label {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--sidebar-muted);
      padding: 0 10px;
      margin: 4px 0 8px;
    }

    .nav-list {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .nav-btn {
      width: 100%;
      border: 0;
      background: transparent;
      color: var(--sidebar-text);
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 12px;
      border-radius: 9px;
      font-family: var(--font-sans);
      font-size: 13px;
      font-weight: 500;
      text-align: left;
      cursor: pointer;
      transition: background 0.16s ease, color 0.16s ease;
      position: relative;
    }
    .nav-btn:hover {
      background: var(--sidebar-hover);
      color: #FFFFFF;
    }
    .nav-btn.active {
      background: var(--sidebar-active);
      color: #FFFFFF;
      font-weight: 600;
    }
    .nav-btn.active::before {
      content: "";
      position: absolute;
      left: 0;
      top: 8px;
      bottom: 8px;
      width: 3px;
      border-radius: 0 3px 3px 0;
      background: #2DD4BF;
    }
    .nav-index {
      font-family: var(--font-mono);
      font-size: 11px;
      color: #5EEAD4;
      opacity: 0.85;
      width: 18px;
      flex-shrink: 0;
    }
    .nav-btn:not(.active) .nav-index {
      color: var(--sidebar-muted);
    }

    .sidebar-footer {
      margin-top: auto;
      padding-top: 16px;
      border-top: 1px solid rgba(255, 255, 255, 0.11);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .meta-badge {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(255, 255, 255, 0.11);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 11px;
      color: var(--sidebar-muted);
    }
    .meta-badge strong {
      display: block;
      color: #FFFFFF;
      font-family: var(--font-mono);
      font-size: 11.5px;
      font-weight: 600;
      margin-top: 2px;
      word-break: break-all;
    }

    /* Main workspace */
    .main-area {
      flex: 1 1 auto;
      min-width: 0;
      display: flex;
      flex-direction: column;
    }

    .topbar {
      background: rgba(255, 255, 255, 0.96);
      border-bottom: 1px solid var(--border);
      padding: 14px 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      position: sticky;
      top: 0;
      z-index: 20;
      backdrop-filter: blur(8px);
    }
    .topbar-left {
      min-width: 0;
    }
    .topbar-title {
      margin: 0;
      font-size: 18px;
      font-weight: 700;
      color: var(--text-primary);
      letter-spacing: -0.01em;
    }
    .topbar-desc {
      margin: 2px 0 0;
      font-size: 12.5px;
      color: var(--text-muted);
    }
    .topbar-right {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-shrink: 0;
      flex-wrap: wrap;
      justify-content: flex-end;
    }

    .mode-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-secondary);
      white-space: nowrap;
    }
    .mode-pill .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--amber);
    }
    .mode-pill.online {
      background: var(--teal-soft);
      border-color: #99F6E4;
      color: var(--teal-ink);
    }
    .mode-pill.online .dot {
      background: var(--teal);
    }
    .release-pill {
      font-family: var(--font-mono);
      font-size: 11.5px;
      padding: 5px 10px;
      border-radius: 7px;
      background: var(--indigo-soft);
      color: #3730A3;
      border: 1px solid #C7D2FE;
      white-space: nowrap;
    }

    .content {
      padding: 22px 28px 36px;
      max-width: 1460px;
      width: 100%;
      margin: 0 auto;
    }

    .view-panel {
      display: none;
    }
    .view-panel.active {
      display: block;
    }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .kpi-card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 15px 16px 14px;
      box-shadow: var(--shadow-card);
      position: relative;
      overflow: hidden;
    }
    .kpi-card::before {
      content: "";
      position: absolute;
      left: 0;
      top: 0;
      right: 0;
      height: 3px;
      background: var(--accent, var(--teal));
    }
    .kpi-label {
      font-size: 12px;
      color: var(--text-muted);
      font-weight: 500;
      margin-bottom: 6px;
    }
    .kpi-value {
      font-size: clamp(16px, 1.32vw, 20px);
      font-weight: 700;
      color: var(--text-primary);
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.025em;
      line-height: 1.28;
      white-space: nowrap;
    }
    .kpi-sub {
      margin-top: 6px;
      font-size: 11.5px;
      color: var(--text-secondary);
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }
    .delta-good {
      color: var(--teal-ink);
      font-weight: 600;
    }
    .delta-warn {
      color: var(--rose);
      font-weight: 600;
    }
    .delta-neutral {
      color: #3730A3;
      font-weight: 600;
    }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 18px;
    }
    .grid-2-asym {
      display: grid;
      grid-template-columns: 1.22fr 0.78fr;
      gap: 16px;
      margin-bottom: 18px;
    }
    .grid-3 {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 18px;
    }

    .card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 18px 20px;
      box-shadow: var(--shadow-card);
      margin-bottom: 18px;
      min-width: 0;
    }
    .grid-2 .card, .grid-2-asym .card, .grid-3 .card {
      margin-bottom: 0;
    }

    .card-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }
    .card-title {
      margin: 0;
      font-size: 15px;
      font-weight: 700;
      color: var(--text-primary);
    }
    .card-sub {
      margin: 3px 0 0;
      font-size: 12px;
      color: var(--text-muted);
    }

    .chip {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      font-family: var(--font-mono);
      border: 1px solid transparent;
      white-space: nowrap;
    }
    .chip-teal { background: var(--teal-soft); color: var(--teal-ink); border-color: #99F6E4; }
    .chip-indigo { background: var(--indigo-soft); color: #3730A3; border-color: #C7D2FE; }
    .chip-coral { background: var(--coral-soft); color: #C2410C; border-color: #FED7AA; }
    .chip-amber { background: var(--amber-soft); color: #B45309; border-color: #FDE68A; }
    .chip-rose { background: var(--rose-soft); color: #BE123C; border-color: #FECDD3; }
    .chip-sky { background: var(--sky-soft); color: #0369A1; border-color: #BAE6FD; }

    .chart-box {
      width: 100%;
      height: 330px;
    }
    .chart-box.tall {
      height: 360px;
    }
    .chart-box.compact {
      height: 295px;
    }
    .chart-fallback {
      height: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--text-muted);
      background: var(--bg-subtle);
      border-radius: var(--radius-md);
      border: 1px dashed var(--border-strong);
      font-size: 13px;
      padding: 16px;
      text-align: center;
    }

    .banner {
      border-radius: var(--radius-lg);
      padding: 16px 20px;
      border: 1px solid var(--border);
      background: var(--bg-card);
      box-shadow: var(--shadow-card);
      margin-bottom: 18px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .banner-indigo {
      border-left: 4px solid var(--indigo);
      background: linear-gradient(90deg, #F5F7FF 0%, #FFFFFF 36%);
    }
    .banner-amber {
      border-left: 4px solid var(--amber);
      background: linear-gradient(90deg, #FFFBEB 0%, #FFFFFF 38%);
    }
    .banner-teal {
      border-left: 4px solid var(--teal);
      background: linear-gradient(90deg, #F0FDFA 0%, #FFFFFF 38%);
    }
    .banner-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .banner-title {
      font-size: 14.5px;
      font-weight: 700;
      color: var(--text-primary);
    }
    .banner-body {
      font-size: 13px;
      color: var(--text-secondary);
      margin: 0;
    }
    .stat-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 22px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-secondary);
    }
    .stat-strip span strong {
      font-family: var(--font-mono);
      color: var(--text-primary);
      font-variant-numeric: tabular-nums;
    }

    .seg-bar {
      display: inline-flex;
      background: var(--bg-subtle);
      padding: 3px;
      border-radius: 10px;
      border: 1px solid var(--border);
      gap: 3px;
    }
    .seg-btn {
      border: 0;
      background: transparent;
      color: var(--text-secondary);
      font-family: var(--font-sans);
      font-size: 12.5px;
      font-weight: 600;
      padding: 6px 14px;
      border-radius: 7px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .seg-btn:hover {
      color: var(--text-primary);
    }
    .seg-btn.active {
      background: var(--sidebar-bg);
      color: #FFFFFF;
      box-shadow: 0 1px 3px rgba(15, 61, 62, 0.2);
    }

    .eval-toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
      flex-wrap: wrap;
    }
    .eval-role-note {
      font-size: 12px;
      color: var(--text-muted);
    }

    /* Tables strictly table-layout: fixed */
    .table-wrap {
      width: 100%;
      overflow-x: auto;
    }
    table.data-table {
      width: 100%;
      table-layout: fixed;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    table.data-table th {
      text-align: left;
      font-weight: 600;
      color: var(--text-secondary);
      background: var(--bg-subtle);
      padding: 9px 10px;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      font-size: 11.5px;
      word-break: break-word;
    }
    table.data-table td {
      padding: 8.5px 10px;
      border-bottom: 1px solid #E8EFED;
      color: var(--text-primary);
      vertical-align: top;
      overflow-wrap: anywhere;
    }
    table.data-table tbody tr:last-child td {
      border-bottom: none;
    }
    table.data-table tbody tr:hover td {
      background: #F8FBFA;
    }
    .num {
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      text-align: right;
    }
    th.num {
      text-align: right;
    }
    .mono {
      font-family: var(--font-mono);
      font-size: 11.8px;
    }

    .mini-stats {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .mini-box {
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 10px 12px;
    }
    .mini-box-label {
      font-size: 11px;
      color: var(--text-muted);
    }
    .mini-box-val {
      font-family: var(--font-mono);
      font-size: 17px;
      font-weight: 700;
      color: var(--text-primary);
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
    }
    .mini-box-sub {
      font-size: 11px;
      color: var(--text-secondary);
      margin-top: 2px;
      font-family: var(--font-mono);
    }

    .kv-list {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 7px 14px;
      font-size: 12.5px;
      margin: 0;
    }
    .kv-list dt {
      color: var(--text-muted);
      white-space: nowrap;
    }
    .kv-list dd {
      margin: 0;
      color: var(--text-primary);
      font-family: var(--font-mono);
      font-size: 12px;
      word-break: break-word;
      text-align: right;
    }

    .note-foot {
      margin-top: 10px;
      font-size: 12px;
      color: var(--text-muted);
      line-height: 1.5;
    }

    /* Workbench live search controls */
    .search-form {
      display: grid;
      grid-template-columns: 1fr 140px 100px 132px;
      gap: 10px;
      align-items: center;
      margin-bottom: 14px;
    }
    .field-input, .field-select {
      height: 38px;
      border-radius: 8px;
      border: 1px solid var(--border-strong);
      background: #FFFFFF;
      color: var(--text-primary);
      padding: 0 12px;
      font-family: var(--font-sans);
      font-size: 13px;
    }
    .field-input:focus, .field-select:focus {
      outline: 2px solid rgba(13, 148, 136, 0.28);
      border-color: var(--teal);
    }
    .btn-primary {
      height: 38px;
      border: 0;
      border-radius: 8px;
      background: var(--teal);
      color: #FFFFFF;
      font-family: var(--font-sans);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    .btn-primary:hover { background: var(--teal-ink); }
    .btn-primary:disabled { background: #8FBDB9; cursor: not-allowed; }

    .btn-outline {
      height: 30px;
      border: 1px solid var(--border-strong);
      border-radius: 7px;
      background: #FFFFFF;
      color: var(--text-secondary);
      font-family: var(--font-sans);
      font-size: 12px;
      font-weight: 500;
      padding: 0 10px;
      cursor: pointer;
    }
    .btn-outline:hover {
      border-color: var(--teal);
      color: var(--teal-ink);
    }

    .compare-col {
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 14px;
      min-width: 0;
    }
    .compare-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 10px;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--border);
      flex-wrap: wrap;
    }
    .hit-item {
      background: #FFFFFF;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 8px;
    }
    .hit-item:last-child { margin-bottom: 0; }
    .hit-meta {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text-muted);
      margin-bottom: 4px;
    }
    .hit-title {
      font-size: 13px;
      font-weight: 600;
      color: var(--text-primary);
      margin-bottom: 3px;
    }
    .hit-snippet {
      font-size: 12px;
      color: var(--text-secondary);
      line-height: 1.45;
      word-break: break-word;
    }
    .code-inline {
      font-family: var(--font-mono);
      font-size: 12px;
      background: #E8F0EE;
      color: #0F3D3E;
      padding: 2px 6px;
      border-radius: 5px;
    }
    .code-block {
      font-family: var(--font-mono);
      font-size: 12px;
      background: #0F292A;
      color: #E6F4F2;
      padding: 12px 14px;
      border-radius: 9px;
      overflow-x: auto;
      margin: 8px 0 0;
      line-height: 1.55;
    }

    .limitation-list {
      margin: 8px 0 0;
      padding-left: 18px;
      color: var(--text-secondary);
      font-size: 12.5px;
    }
    .limitation-list li {
      margin-bottom: 5px;
    }

    .portal-footer {
      margin-top: 22px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      font-size: 11.5px;
      color: var(--text-muted);
    }

    @media (max-width: 1240px) {
      .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .grid-2-asym { grid-template-columns: 1fr; }
      .grid-3 { grid-template-columns: 1fr; }
    }
    @media (max-width: 980px) {
      .app-shell { flex-direction: column; }
      .sidebar {
        width: 100%;
        flex: none;
        height: auto;
        position: static;
        padding: 14px;
      }
      .nav-list {
        flex-direction: row;
        flex-wrap: wrap;
      }
      .nav-btn { width: auto; }
      .sidebar-footer { display: none; }
      .grid-2 { grid-template-columns: 1fr; }
      .search-form { grid-template-columns: 1fr 1fr; }
      .topbar { padding: 12px 16px; }
      .content { padding: 16px; }
    }
    @media (max-width: 640px) {
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .mini-stats { grid-template-columns: 1fr; }
      .search-form { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-mark" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
            <rect x="3" y="11" width="4" height="10" rx="1" fill="#E6FFFA"/>
            <rect x="10" y="5" width="4" height="16" rx="1" fill="#5EEAD4"/>
            <rect x="17" y="14" width="4" height="7" rx="1" fill="#C7D2FE"/>
            <circle cx="19" cy="8" r="2.5" fill="#FB923C"/>
          </svg>
        </div>
        <div>
          <div class="brand-title">ArXiv 语料治理评测</div>
          <div class="brand-sub" id="sidebar-version">v1.0.0 · full</div>
        </div>
      </div>

      <div class="nav-label">分析视图</div>
      <nav class="nav-list" role="tablist" aria-label="主导航">
        <button class="nav-btn active" type="button" data-tab="overview" role="tab" aria-selected="true">
          <span class="nav-index">01</span>
          <span>治理漏斗与四阶段审计</span>
        </button>
        <button class="nav-btn" type="button" data-tab="eval" role="tab" aria-selected="false">
          <span class="nav-index">02</span>
          <span>240 题配对统计检验</span>
        </button>
        <button class="nav-btn" type="button" data-tab="benchmark" role="tab" aria-selected="false">
          <span class="nav-index">03</span>
          <span>PG 18 存储与并发压测</span>
        </button>
        <button class="nav-btn" type="button" data-tab="workbench" role="tab" aria-selected="false">
          <span class="nav-index">04</span>
          <span>双版本检索对比工作台</span>
        </button>
      </nav>

      <div class="sidebar-footer">
        <div class="meta-badge">
          存储适配器
          <strong id="sidebar-adapter">-</strong>
        </div>
        <div class="meta-badge">
          本地表示模型
          <strong id="sidebar-model">-</strong>
        </div>
        <div class="meta-badge">
          发布快照
          <strong id="sidebar-release">-</strong>
        </div>
      </div>
    </aside>

    <div class="main-area">
      <header class="topbar">
        <div class="topbar-left">
          <h1 class="topbar-title" id="view-title">语料治理漏斗与四阶段审计</h1>
          <p class="topbar-desc" id="view-desc">两份真实 ArXiv CSV 的 Schema 统一、PII 脱敏、MinHash LSH 近似去重与 Q1–Q6 质量分布核验</p>
        </div>
        <div class="topbar-right">
          <span class="release-pill" id="topbar-release">-</span>
          <span class="mode-pill" id="mode-pill">
            <span class="dot"></span>
            <span id="mode-label">离线快照模式（静态交互）</span>
          </span>
          <button class="btn-outline" id="btn-retry-health" type="button" style="display:none;">重新探测 API</button>
        </div>
      </header>

      <main class="content">
        <!-- VIEW 1: OVERVIEW -->
        <section class="view-panel active" id="panel-overview" role="tabpanel">
          <div class="kpi-grid" id="overview-kpis"></div>

          <div class="grid-2-asym">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">四阶段语料与片段规模变化</h2>
                  <p class="card-sub">从双版本原始 CSV 到治理留存论文与 900 字重叠切片（overlap=150）的压缩过程</p>
                </div>
                <span class="chip chip-teal" id="chip-chunk-ratio">-</span>
              </div>
              <div class="chart-box" id="chart-funnel"></div>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">重复簇规模分布直方图</h2>
                  <p class="card-sub">阶段 2 聚类后各簇包含原始文档数的频次分布（对数纵轴，共 41,209 簇）</p>
                </div>
                <span class="chip chip-indigo" id="chip-max-cluster">-</span>
              </div>
              <div class="chart-box" id="chart-cluster-hist"></div>
            </div>
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">阶段 1 规范化、脱敏与双源 Schema 映射</h2>
                  <p class="card-sub">处理 LaTeX 规范化与隐私字段替换，保留原始记录行数（dropped_docs = 0）</p>
                </div>
                <span class="chip chip-coral" id="chip-pii-docs">-</span>
              </div>
              <div class="mini-stats" id="pii-mini-stats"></div>
              <div class="table-wrap">
                <table class="data-table">
                  <colgroup>
                    <col style="width: 34%;" />
                    <col style="width: 15%;" />
                    <col style="width: 17%;" />
                    <col style="width: 17%;" />
                    <col style="width: 17%;" />
                  </colgroup>
                  <thead>
                    <tr>
                      <th>源文件</th>
                      <th class="num">行数</th>
                      <th class="num">体积</th>
                      <th>摘要字段映射</th>
                      <th>主题字段</th>
                    </tr>
                  </thead>
                  <tbody id="tbody-sources"></tbody>
                </table>
              </div>
              <p class="note-foot" id="stage1-reject-note"></p>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">阶段 2 MinHash LSH 分桶与核验审计</h2>
                  <p class="card-sub">128 排列 / 16 带 × 8 行签名（5-gram），精确 Jaccard ≥ 4/5（0.80）复核</p>
                </div>
                <span class="chip chip-sky" id="chip-lsh-pairs">-</span>
              </div>
              <div class="mini-stats" id="lsh-mini-stats"></div>
              <dl class="kv-list" id="lsh-kv"></dl>
              <p class="note-foot" id="lsh-recall-note"></p>
            </div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title">阶段 3 质量规则（Q1–Q6）命中与分位数前后对照</h2>
                <p class="card-sub">规则独立命中计数与主因互斥剔除计数并列展示，剔除 35 篇代表文档并标记关联簇成员 76 条</p>
              </div>
              <span class="chip chip-amber" id="chip-stage3-drop">-</span>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <colgroup>
                  <col style="width: 18%;" />
                  <col style="width: 15%;" />
                  <col style="width: 8%;" />
                  <col style="width: 8%;" />
                  <col style="width: 10%;" />
                  <col style="width: 10%;" />
                  <col style="width: 10%;" />
                  <col style="width: 10.5%;" />
                  <col style="width: 10.5%;" />
                </colgroup>
                <thead>
                  <tr>
                    <th>规则与指标</th>
                    <th>判定阈值</th>
                    <th class="num">独立命中</th>
                    <th class="num">主因剔除</th>
                    <th class="num">p01 前→后</th>
                    <th class="num">p05 前→后</th>
                    <th class="num">p50 前→后</th>
                    <th class="num">p95 前→后</th>
                    <th class="num">p99 前→后</th>
                  </tr>
                </thead>
                <tbody id="tbody-quality"></tbody>
              </table>
            </div>
          </div>
        </section>

        <!-- VIEW 2: EVALUATION -->
        <section class="view-panel" id="panel-eval" role="tabpanel">
          <div class="eval-toolbar">
            <div class="seg-bar" role="tablist" aria-label="检索模式切换">
              <button class="seg-btn active" type="button" data-eval-mode="hybrid">Hybrid 主实验 (RRF)</button>
              <button class="seg-btn" type="button" data-eval-mode="dense">Dense 诊断 (SVD-128)</button>
              <button class="seg-btn" type="button" data-eval-mode="bm25">BM25 诊断 (词频倒排)</button>
            </div>
            <div class="eval-role-note" id="eval-role-note"></div>
          </div>

          <div class="banner banner-indigo" id="eval-verdict-banner">
            <div class="banner-top">
              <div class="banner-title" id="verdict-title">预设主指标判定：Hybrid Recall@5</div>
              <span class="chip chip-indigo" id="verdict-chip">verdict = insufficient_evidence</span>
            </div>
            <p class="banner-body" id="verdict-body"></p>
            <div class="stat-strip" id="verdict-strip"></div>
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">v1_raw 与 v2_curated 六项检索指标对照</h2>
                  <p class="card-sub">240 道冻结配对查询（4 类 × 60 题，8-gram 零重叠），纵轴统一上限 100%</p>
                </div>
                <span class="chip chip-teal" id="eval-mode-chip">hybrid</span>
              </div>
              <div class="chart-box tall" id="chart-eval-bars"></div>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">分层配对 Bootstrap 95% 置信区间森林图</h2>
                  <p class="card-sub" id="forest-sub">B − A 点估计及 95% CI（单位：百分点 pp，零线左侧代表 B 低于 A）</p>
                </div>
                <span class="chip chip-amber" id="chip-boot-n">-</span>
              </div>
              <div class="chart-box tall" id="chart-forest"></div>
              <p class="note-foot" id="forest-latency-note"></p>
            </div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title">4 类 × 60 题分层配对结果明细</h2>
                <p class="card-sub">分层切片仅作探索性分析，正式假设检验结论以全体 240 题 hybrid Recall@5 为准</p>
              </div>
              <span class="chip chip-sky">n = 240 · seed = 2026</span>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <colgroup>
                  <col style="width: 22%;" />
                  <col style="width: 7%;" />
                  <col style="width: 11.5%;" />
                  <col style="width: 11.5%;" />
                  <col style="width: 11.5%;" />
                  <col style="width: 11.5%;" />
                  <col style="width: 11.5%;" />
                  <col style="width: 13.5%;" />
                </colgroup>
                <thead>
                  <tr>
                    <th>查询分层（A → B）</th>
                    <th class="num">题数</th>
                    <th class="num">Recall@1</th>
                    <th class="num">Recall@5</th>
                    <th class="num">Recall@10</th>
                    <th class="num">MRR@10</th>
                    <th class="num">NDCG@10</th>
                    <th class="num">Dup@5</th>
                  </tr>
                </thead>
                <tbody id="tbody-eval-cats"></tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title">假设检验与 Holm-Bonferroni 多重校正明细</h2>
                <p class="card-sub">二元命中指标采用精确双侧 McNemar 检验，连续排序指标采用动态规划精确 Wilcoxon 符号秩检验</p>
              </div>
              <span class="chip chip-indigo">α = 0.05</span>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <colgroup>
                  <col style="width: 13%;" />
                  <col style="width: 21%;" />
                  <col style="width: 28%;" />
                  <col style="width: 11%;" />
                  <col style="width: 10%;" />
                  <col style="width: 10%;" />
                  <col style="width: 7%;" />
                </colgroup>
                <thead>
                  <tr>
                    <th>检验指标</th>
                    <th>检验方法</th>
                    <th>配对列联 / 秩和统计量</th>
                    <th class="num">Δ (B − A)</th>
                    <th class="num">原始 p</th>
                    <th class="num">Holm p</th>
                    <th>判定</th>
                  </tr>
                </thead>
                <tbody id="tbody-stat-tests"></tbody>
              </table>
            </div>
          </div>
        </section>

        <!-- VIEW 3: BENCHMARK -->
        <section class="view-panel" id="panel-benchmark" role="tabpanel">
          <div class="banner banner-teal" id="pg-banner">
            <div class="banner-top">
              <div class="banner-title" id="pg-banner-title">PostgreSQL 18 存储适配：pgvector HNSW 已启用</div>
              <span class="chip chip-teal" id="pg-adapter-chip">-</span>
            </div>
            <p class="banner-body" id="pg-banner-body"></p>
            <div class="stat-strip" id="pg-banner-strip"></div>
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">6 组合并发延迟分布（p50 / p95 / p99）</h2>
                  <p class="card-sub">本地 FastAPI · 精确点积 / BM25，单位：ms</p>
                </div>
                <span class="chip chip-sky" id="bench-proto-chip">-</span>
              </div>
              <div class="chart-box" id="chart-bench-latency"></div>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">6 组合并发吞吐量（RPS）对照</h2>
                  <p class="card-sub">治理后索引体积下降 62.00%，三路检索模式吞吐同步上升</p>
                </div>
                <span class="chip chip-teal" id="bench-error-chip">-</span>
              </div>
              <div class="chart-box" id="chart-bench-rps"></div>
            </div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title">6 组合并发压测明细表</h2>
                <p class="card-sub" id="bench-env-sub">-</p>
              </div>
              <span class="chip chip-indigo">top_k = 10 · 0 错误 · 0 串读</span>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <colgroup>
                  <col style="width: 14%;" />
                  <col style="width: 12%;" />
                  <col style="width: 10%;" />
                  <col style="width: 11%;" />
                  <col style="width: 11%;" />
                  <col style="width: 11%;" />
                  <col style="width: 11%;" />
                  <col style="width: 10%;" />
                  <col style="width: 10%;" />
                </colgroup>
                <thead>
                  <tr>
                    <th>语料视图</th>
                    <th>检索模式</th>
                    <th class="num">并发</th>
                    <th class="num">p50 (ms)</th>
                    <th class="num">p95 (ms)</th>
                    <th class="num">p99 (ms)</th>
                    <th class="num">RPS</th>
                    <th class="num">错误率</th>
                    <th class="num">串读数</th>
                  </tr>
                </thead>
                <tbody id="tbody-bench"></tbody>
              </table>
            </div>
          </div>

          <div class="grid-3">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">本地降维模型指纹</h2>
                  <p class="card-sub">TF-IDF + TruncatedSVD 128 维（非神经 Embedding，排除 240 评测实体）</p>
                </div>
              </div>
              <dl class="kv-list" id="model-kv"></dl>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">双视图索引与 BM25 结构</h2>
                  <p class="card-sub">稠密矩阵、倒排索引与检索元数据合计体积</p>
                </div>
              </div>
              <dl class="kv-list" id="index-kv"></dl>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">增量缓存与墓碑审计</h2>
                  <p class="card-sub">按内容 SHA-256 复用嵌入向量并跟踪版本变更</p>
                </div>
              </div>
              <dl class="kv-list" id="inc-kv"></dl>
            </div>
          </div>
        </section>

        <!-- VIEW 4: WORKBENCH -->
        <section class="view-panel" id="panel-workbench" role="tabpanel">
          <div class="banner banner-teal" id="wb-mode-banner">
            <div class="banner-top">
              <div class="banner-title" id="wb-banner-title">双版本实时检索对照</div>
              <span class="chip chip-amber" id="wb-status-chip">等待在线 API</span>
            </div>
            <p class="banner-body" id="wb-banner-body"></p>
          </div>

          <div class="card" id="wb-live-card" style="display:none;">
            <div class="card-header">
              <div>
                <h2 class="card-title">在线左右分屏对照查询（raw vs curated）</h2>
                <p class="card-sub">同一问题并行调用 POST /v1/retrieval/search，浏览器本地不持久化查询文本</p>
              </div>
            </div>
            <form class="search-form" id="search-form">
              <input class="field-input" id="search-query" type="text" maxlength="1000" required placeholder="输入英文学术检索词，例如：contrastive representation regularization" />
              <select class="field-select" id="search-mode" aria-label="检索模式">
                <option value="hybrid">hybrid (RRF)</option>
                <option value="dense">dense (SVD-128)</option>
                <option value="bm25">bm25</option>
              </select>
              <select class="field-select" id="search-topk" aria-label="返回条数">
                <option value="5">top_k = 5</option>
                <option value="10" selected>top_k = 10</option>
                <option value="20">top_k = 20</option>
              </select>
              <button class="btn-primary" id="search-submit" type="submit">并排检索对比</button>
            </form>
            <div id="search-error" class="note-foot" style="color:var(--rose); display:none; margin-bottom:10px;"></div>
            <div class="grid-2">
              <div class="compare-col">
                <div class="compare-head">
                  <strong>v1_raw（未治理对照）</strong>
                  <span class="chip chip-coral" id="raw-meta-chip">未查询</span>
                </div>
                <div id="raw-results"><div class="note-foot">提交查询后在此显示未治理视图的返回结果。</div></div>
              </div>
              <div class="compare-col">
                <div class="compare-head">
                  <strong>v2_curated（四阶段治理后）</strong>
                  <span class="chip chip-teal" id="cur-meta-chip">未查询</span>
                </div>
                <div id="cur-results"><div class="note-foot">提交查询后在此显示治理后视图的返回结果。</div></div>
              </div>
            </div>
          </div>

          <div class="card" id="wb-offline-guide">
            <div class="card-header">
              <div>
                <h2 class="card-title">本地启动在线 API 与同源对照方式</h2>
                <p class="card-sub">当前通过离线快照打开；通过 FastAPI 托管本页面后自动解锁实时双版检索</p>
              </div>
              <span class="chip chip-sky">file:// 安全静默离线</span>
            </div>
            <p class="note-foot" style="margin-top:0;">在项目根目录运行以下命令启动服务，然后访问 <span class="code-inline">http://127.0.0.1:8000/</span>：</p>
            <pre class="code-block">rag-corpus serve --host 127.0.0.1 --port 8000</pre>
            <p class="note-foot">请求审计中间件仅记录 <span class="code-inline">request_id</span>、<span class="code-inline">corpus_version</span>、<span class="code-inline">mode</span>、HTTP 状态码与耗时，不记录查询正文或个人信息。</p>
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">实时 API 接口契约</h2>
                  <p class="card-sub">与 src/corpus/api/app.py 及 schemas.py 严格一致</p>
                </div>
              </div>
              <div class="table-wrap">
                <table class="data-table">
                  <colgroup>
                    <col style="width: 14%;" />
                    <col style="width: 31%;" />
                    <col style="width: 28%;" />
                    <col style="width: 27%;" />
                  </colgroup>
                  <thead>
                    <tr>
                      <th>方法</th>
                      <th>路由</th>
                      <th>请求参数</th>
                      <th>返回状态与说明</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><span class="chip chip-teal">GET</span></td>
                      <td class="mono">/healthz</td>
                      <td>无</td>
                      <td>200/503；返回 release_id、adapter、model_id、degraded_reason</td>
                    </tr>
                    <tr>
                      <td><span class="chip chip-indigo">POST</span></td>
                      <td class="mono">/v1/retrieval/search</td>
                      <td>query (1..1000)、corpus_version (raw/curated)、mode、top_k (1..100)</td>
                      <td>200/422/503；返回排序片段、actual_mode、latency_ms</td>
                    </tr>
                    <tr>
                      <td><span class="chip chip-teal">GET</span></td>
                      <td class="mono">/v1/corpus/snapshots</td>
                      <td>cursor、limit (1..100)</td>
                      <td>200；游标分页返回快照治理计数、索引体积与回滚状态</td>
                    </tr>
                    <tr>
                      <td><span class="chip chip-teal">GET</span></td>
                      <td class="mono">/v1/eval/comparison</td>
                      <td>eval_run_id（可选）</td>
                      <td>200/202/404；返回配对评测报告，运行中返回 202</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">快照元数据与隐私边界审计</h2>
                  <p class="card-sub">仅含聚合统计与哈希摘要，不含原文、查询题干或实体编号</p>
                </div>
                <span class="chip chip-teal">脱敏白名单校验</span>
              </div>
              <dl class="kv-list" id="audit-kv"></dl>
              <div style="margin-top:12px; padding-top:10px; border-top:1px solid var(--border);">
                <div style="font-size:12px; font-weight:600; color:var(--text-primary);">已知边界与方法限制</div>
                <ul class="limitation-list" id="limitation-list"></ul>
              </div>
            </div>
          </div>
        </section>

        <footer class="portal-footer">
          <span id="footer-left">离线快照构建 · Apache ECharts 5.5.1</span>
          <span id="footer-right">-</span>
        </footer>
      </main>
    </div>
  </div>

  <script id="portal-snapshot" type="application/json">__PORTAL_SNAPSHOT_JSON__</script>
  <script>
    (function () {
      "use strict";

      const rawJson = document.getElementById("portal-snapshot").textContent || "{}";
      const SNAP = JSON.parse(rawJson);

      const PALETTE = {
        pineDark: "#0F3D3E",
        teal: "#0D9488",
        indigo: "#4F46E5",
        coral: "#EA580C",
        amber: "#D97706",
        rose: "#E11D48",
        sky: "#0284C7",
        grid: "#E4ECE9",
        axis: "#9EB0AC",
        label: "#2E4746",
        muted: "#647C7A"
      };

      const VIEW_META = {
        overview: {
          title: "语料治理漏斗与四阶段审计",
          desc: "两份真实 ArXiv CSV 的 Schema 统一、PII 脱敏、MinHash LSH 近似去重与 Q1–Q6 质量分布核验"
        },
        eval: {
          title: "240 题冻结派生查询配对评测（离线精确余弦）",
          desc: "预设主指标 hybrid Recall@5 配对判定、分层 Bootstrap 95% 置信区间与 Holm-Bonferroni 校正（不可外推至开放域流量）"
        },
        benchmark: {
          title: "本地索引结构、PG 18 存储适配与 6 组合 10 并发压测",
          desc: "PostgreSQL 18 扩展探测状态（HNSW 用于存储与建索引）、TF-IDF+SVD-128 本地模型及本地 FastAPI 6 组合 10 并发压测（稠密精确点积，Hybrid 融合 BM25）"
        },
        workbench: {
          title: "双版本检索对比工作台",
          desc: "同源在线 API 探测、raw 与 curated 并排检索及快照隐私边界审计"
        }
      };

      const CAT_LABELS = {
        technical_concept: "技术概念检索",
        cross_version_near_dup: "跨版本近似重复",
        noise_template_robustness: "噪声模板稳健性",
        fine_grained_comparison: "细粒度对比查询"
      };

      const METRIC_LABELS = {
        recall_at_1: "Recall@1",
        recall_at_5: "Recall@5",
        recall_at_10: "Recall@10",
        mrr_at_10: "MRR@10",
        ndcg_at_10: "NDCG@10",
        dup_at_5: "Dup@5"
      };

      const Q_RULES = [
        { key: "Q1", distKey: "Q1_char_len", name: "Q1 字符长度", thresh: "[120, 12000]", unit: "int" },
        { key: "Q2", distKey: "Q2_word_count", name: "Q2 词数范围", thresh: "[30, 2000]", unit: "int" },
        { key: "Q3", distKey: "Q3_alnum_ratio", name: "Q3 字母数字占比", thresh: "≥ 0.60", unit: "ratio" },
        { key: "Q4", distKey: "Q4_trigram_dup_ratio", name: "Q4 3-gram 重复率", thresh: "≤ 0.30", unit: "ratio" },
        { key: "Q5", distKey: "Q5_punct_symbol_ratio", name: "Q5 标点符号占比", thresh: "≤ 0.35", unit: "ratio" },
        { key: "Q6", distKey: "Q6_footer_coverage", name: "Q6 页脚模板占比", thresh: "< 0.20", unit: "ratio" }
      ];

      const charts = {};
      let currentTab = "overview";
      let currentEvalMode = "hybrid";
      let apiOnline = false;

      function fmtInt(n) {
        if (n === null || n === undefined || Number.isNaN(n)) return "-";
        return Math.round(n).toLocaleString("en-US");
      }
      function fmtPct(ratio, digits) {
        if (ratio === null || ratio === undefined || Number.isNaN(ratio)) return "-";
        return (ratio * 100).toFixed(digits === undefined ? 2 : digits) + "%";
      }
      function fmtPP(ratio, digits) {
        if (ratio === null || ratio === undefined || Number.isNaN(ratio)) return "-";
        const v = ratio * 100;
        if (Math.abs(v) < 1e-9) return "0 pp";
        const d = digits === undefined ? 2 : digits;
        return (v > 0 ? "+" : "") + v.toFixed(d) + " pp";
      }
      function fmtAxisPP(val) {
        if (Math.abs(val) < 1e-9) return "0";
        return (val > 0 ? "+" : "") + Math.round(val) + "pp";
      }
      function fmtNum(val, digits) {
        if (val === null || val === undefined || Number.isNaN(val)) return "-";
        return Number(val).toFixed(digits === undefined ? 2 : digits);
      }
      function fmtP(p) {
        if (p === null || p === undefined || Number.isNaN(p)) return "-";
        if (p < 0.0001) return p.toExponential(2);
        if (p < 0.01) return p.toFixed(5);
        return p.toFixed(3);
      }
      function fmtMB(bytes, digits) {
        if (bytes === null || bytes === undefined || Number.isNaN(bytes)) return "-";
        return (bytes / 1e6).toFixed(digits === undefined ? 2 : digits) + " MB";
      }
      function trimFloat(val, digits) {
        if (val === null || val === undefined || Number.isNaN(val)) return "-";
        return parseFloat(Number(val).toFixed(digits === undefined ? 4 : digits)).toString();
      }
      function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
      }

      function getChart(id) {
        const dom = document.getElementById(id);
        if (!dom) return null;
        if (!window.echarts) {
          if (!dom.querySelector(".chart-fallback")) {
            dom.innerHTML = "";
            dom.appendChild(el("div", "chart-fallback", "未加载到 Apache ECharts 5.5.1 CDN，当前处于离线无图表环境，表格与统计指标仍可完整查阅。"));
          }
          return null;
        }
        if (!charts[id]) {
          charts[id] = window.echarts.init(dom, null, { renderer: "canvas" });
        }
        return charts[id];
      }

      function resizeVisibleCharts() {
        const activePanel = document.getElementById("panel-" + currentTab);
        if (!activePanel) return;
        activePanel.querySelectorAll(".chart-box").forEach(function (box) {
          const ch = charts[box.id];
          if (ch) ch.resize();
        });
      }

      function getEvalBlock(mode) {
        if (mode === "hybrid") return SNAP.evaluation.primary_experiment;
        return SNAP.evaluation.diagnostics[mode];
      }

      function populateStaticChrome() {
        const ad = SNAP.index.adapter;
        document.getElementById("sidebar-version").textContent = "v" + SNAP.schema_version + " · " + SNAP.mode;
        document.getElementById("sidebar-adapter").textContent = ad.adapter;
        document.getElementById("sidebar-model").textContent = SNAP.index.model.model_id;
        document.getElementById("sidebar-release").textContent = SNAP.release_id;
        document.getElementById("topbar-release").textContent = SNAP.release_id;
        const ts = (SNAP.generated_at || "").replace("T", " ").replace(/\.\d+\+00:00$/, " UTC");
        document.getElementById("footer-right").textContent = "快照生成时间：" + ts + " · PostgreSQL " + (ad.pg_version || "-");
      }

      function renderOverview() {
        const st = SNAP.stages;
        const ov = st.overall;
        const s1 = st.stage1_normalize_pii;
        const s2 = st.stage2_dedup_lsh;
        const s3 = st.stage3_quality;
        const s4 = st.stage4_chunking;
        const idx = SNAP.index;
        const prim = SNAP.evaluation.primary_experiment.overall;
        const benchMap = {};
        SNAP.benchmark.results.forEach(function (r) {
          benchMap[r.corpus_version + "_" + r.mode] = r;
        });
        const hRaw = benchMap.raw_hybrid;
        const hCur = benchMap.curated_hybrid;
        const latDropPct = ((hCur.p95_ms - hRaw.p95_ms) / hRaw.p95_ms) * 100;

        const kpis = [
          {
            label: "治理留存论文",
            value: fmtInt(ov.input_docs) + " → " + fmtInt(ov.curated_docs),
            sub: "文档压缩率 " + fmtPct(ov.document_compression_ratio),
            subClass: "delta-good",
            accent: PALETTE.teal
          },
          {
            label: "索引切片压缩",
            value: fmtInt(s4.raw_chunks) + " → " + fmtInt(s4.curated_chunks),
            sub: "片段压缩率 " + fmtPct(ov.chunk_compression_ratio),
            subClass: "delta-neutral",
            accent: PALETTE.indigo
          },
          {
            label: "索引体积压缩",
            value: fmtPct(idx.index_volume_compression_ratio),
            sub: fmtMB(idx.v1_raw.index_bytes, 1) + " → " + fmtMB(idx.v2_curated.index_bytes, 1),
            subClass: "delta-good",
            accent: PALETTE.sky
          },
          {
            label: "Top-5 重复污染 Dup@5",
            value: fmtPct(prim.dup_at_5.a_raw) + " → " + fmtPct(prim.dup_at_5.b_curated),
            sub: "绝对变化 " + fmtPP(prim.dup_at_5.delta_b_minus_a),
            subClass: "delta-good",
            accent: PALETTE.coral
          },
          {
            label: "Hybrid p95 并发延迟",
            value: fmtNum(hRaw.p95_ms, 1) + " → " + fmtNum(hCur.p95_ms, 1) + " ms",
            sub: "本地精确点积/BM25 · " + latDropPct.toFixed(1) + "% (10 并发)",
            subClass: "delta-good",
            accent: PALETTE.amber
          }
        ];

        const kpiWrap = document.getElementById("overview-kpis");
        kpiWrap.innerHTML = "";
        kpis.forEach(function (k) {
          const card = el("div", "kpi-card");
          card.style.setProperty("--accent", k.accent);
          card.appendChild(el("div", "kpi-label", k.label));
          card.appendChild(el("div", "kpi-value", k.value));
          const sub = el("div", "kpi-sub " + k.subClass, k.sub);
          card.appendChild(sub);
          kpiWrap.appendChild(card);
        });

        document.getElementById("chip-chunk-ratio").textContent = "切片压缩 " + fmtPct(s4.chunk_compression_ratio);
        document.getElementById("chip-max-cluster").textContent = "最大簇 " + s2.max_cluster_size + " 篇";
        document.getElementById("chip-pii-docs").textContent = "波及 " + fmtInt(s1.pii_docs_affected.any_docs) + " 篇";
        document.getElementById("chip-lsh-pairs").textContent = "候选 " + s2.lsh_buckets.unique_candidate_pairs + " 对";
        document.getElementById("chip-stage3-drop").textContent = "剔除 " + s3.dropped_docs + " 篇";

        // PII mini stats
        const piiBox = document.getElementById("pii-mini-stats");
        piiBox.innerHTML = "";
        [
          { label: "URL 替换次数", val: fmtInt(s1.pii_hits.url_count), sub: "涉及 " + fmtInt(s1.pii_docs_affected.url_docs) + " 篇" },
          { label: "邮箱替换次数", val: fmtInt(s1.pii_hits.email_count), sub: "涉及 " + fmtInt(s1.pii_docs_affected.email_docs) + " 篇" },
          { label: "电话替换次数", val: fmtInt(s1.pii_hits.phone_count), sub: "涉及 " + fmtInt(s1.pii_docs_affected.phone_docs) + " 篇" }
        ].forEach(function (item) {
          const b = el("div", "mini-box");
          b.appendChild(el("div", "mini-box-label", item.label));
          b.appendChild(el("div", "mini-box-val", item.val));
          b.appendChild(el("div", "mini-box-sub", item.sub));
          piiBox.appendChild(b);
        });

        // Sources table
        const srcBody = document.getElementById("tbody-sources");
        srcBody.innerHTML = "";
        st.sources_summary.forEach(function (src) {
          const tr = document.createElement("tr");
          tr.appendChild(el("td", "mono", src.source_name));
          tr.appendChild(el("td", "num", fmtInt(src.parsed_rows)));
          tr.appendChild(el("td", "num", fmtMB(src.byte_size, 2)));
          tr.appendChild(el("td", "mono", src.column_mapping.abstract_col));
          tr.appendChild(el("td", "mono", src.column_mapping.subjects_col));
          srcBody.appendChild(tr);
        });
        document.getElementById("stage1-reject-note").textContent =
          "阶段 1 异常拒收统计：empty_body=" + s1.reject_reasons.empty_body +
          "、low_printable_ratio=" + s1.reject_reasons.low_printable_ratio +
          "、no_letters=" + s1.reject_reasons.no_letters +
          "、non_latin_language=" + s1.reject_reasons.non_latin_language + "。";

        // LSH mini stats & kv
        const lshBox = document.getElementById("lsh-mini-stats");
        lshBox.innerHTML = "";
        [
          { label: "精确哈希移除", val: fmtInt(s2.exact_duplicates_removed), sub: "去重率 " + fmtPct(s2.exact_dedup_rate) },
          { label: "LSH 近似移除", val: fmtInt(s2.near_duplicates_removed), sub: "核验通过 / 拒绝 " + s2.verified_accepted_pairs + " / " + s2.verified_rejected_pairs },
          { label: "重复簇总数", val: fmtInt(s2.cluster_count), sub: "单篇簇 " + fmtInt(s2.cluster_size_histogram["1"] || 0) }
        ].forEach(function (item) {
          const b = el("div", "mini-box");
          b.appendChild(el("div", "mini-box-label", item.label));
          b.appendChild(el("div", "mini-box-val", item.val));
          b.appendChild(el("div", "mini-box-sub", item.sub));
          lshBox.appendChild(b);
        });

        const lshKv = document.getElementById("lsh-kv");
        lshKv.innerHTML = "";
        [
          ["参与 LSH 文档数", fmtInt(s2.lsh_buckets.eligible_docs)],
          ["过短跳过文档数", fmtInt(s2.lsh_buckets.skipped_short_docs)],
          ["非平凡桶数量 / 最大桶尺寸", fmtInt(s2.lsh_buckets.non_trivial_buckets) + " / " + s2.lsh_buckets.max_bucket_size],
          ["超大桶 (>32 篇)", fmtInt(s2.lsh_buckets.large_buckets_gt_32)],
          ["边界带 [0.75, 0.80) 全量/抽样", s2.boundary_audit_counts.band_075_080_total + " / " + s2.boundary_audit_counts.band_075_080_sampled],
          ["边界带 [0.80, 0.85] 全量/抽样", s2.boundary_audit_counts.band_080_085_total + " / " + s2.boundary_audit_counts.band_080_085_sampled]
        ].forEach(function (pair) {
          lshKv.appendChild(el("dt", "", pair[0]));
          lshKv.appendChild(el("dd", "", pair[1]));
        });
        const ex = s2.exhaustive_500_recall;
        document.getElementById("lsh-recall-note").textContent =
          "500 篇随机子样本两两穷举审计：发现达阈值真重复对 " + ex.true_pairs_above_threshold +
          " 对，因分母为 0，召回率记为不可估计（estimable=" + ex.estimable + "）。";

        // Quality table
        const qBody = document.getElementById("tbody-quality");
        qBody.innerHTML = "";
        Q_RULES.forEach(function (rule) {
          const tr = document.createElement("tr");
          tr.appendChild(el("td", "", rule.name));
          tr.appendChild(el("td", "mono", rule.thresh));
          tr.appendChild(el("td", "num", fmtInt(s3.independent_rule_hits[rule.key])));
          tr.appendChild(el("td", "num", fmtInt(s3.exclusive_primary_drops[rule.key])));
          ["p01", "p05", "p50", "p95", "p99"].forEach(function (qKey) {
            const bf = s3.quantiles_before[rule.distKey][qKey];
            const af = s3.quantiles_after[rule.distKey][qKey];
            const txt = rule.unit === "int"
              ? (trimFloat(bf, 1) + " → " + trimFloat(af, 1))
              : (Number(bf).toFixed(3) + " → " + Number(af).toFixed(3));
            tr.appendChild(el("td", "num", txt));
          });
          qBody.appendChild(tr);
        });

        // Chart 1: Funnel + Chunk comparison
        const cFunnel = getChart("chart-funnel");
        if (cFunnel) {
          const stages = [
            "原始输入\n(文档)",
            "规范化脱敏\n(文档)",
            "精确去重后\n(文档)",
            "LSH 去重后\n(文档)",
            "质量过滤后\n(文档)",
            "v1_raw 切片\n(Chunk)",
            "v2_curated 切片\n(Chunk)"
          ];
          const values = [
            { value: s1.input_docs, itemStyle: { color: PALETTE.coral } },
            { value: s1.output_docs, itemStyle: { color: PALETTE.amber } },
            { value: s2.after_exact_dedup, itemStyle: { color: PALETTE.sky } },
            { value: s2.output_docs, itemStyle: { color: PALETTE.teal } },
            { value: s3.output_docs, itemStyle: { color: PALETTE.pineDark } },
            { value: s4.raw_chunks, itemStyle: { color: PALETTE.rose } },
            { value: s4.curated_chunks, itemStyle: { color: PALETTE.indigo } }
          ];
          cFunnel.setOption({
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              formatter: function (params) {
                const p = params[0];
                const label = p.name.replace(/\n/g, " ");
                const base = p.dataIndex < 5 ? ov.input_docs : s4.raw_chunks;
                const pct = ((p.value / base) * 100).toFixed(2) + "%";
                const ref = p.dataIndex < 5 ? "占原始论文" : "占 raw 切片";
                return "<strong>" + label + "</strong><br/>数量：" + fmtInt(p.value) + "<br/>" + ref + "：" + pct;
              }
            },
            legend: {
              top: 6,
              right: 10,
              itemWidth: 12,
              itemHeight: 10,
              textStyle: { color: PALETTE.label, fontSize: 11.5 },
              data: ["文档阶段", "切片对照"]
            },
            grid: { top: 72, left: 66, right: 20, bottom: 52 },
            xAxis: {
              type: "category",
              data: stages,
              axisLine: { lineStyle: { color: PALETTE.axis } },
              axisLabel: { color: PALETTE.label, fontSize: 11, interval: 0, lineHeight: 15 }
            },
            yAxis: {
              type: "value",
              name: "条数",
              nameGap: 14,
              nameTextStyle: { color: PALETTE.muted, fontSize: 11.5, align: "right" },
              max: 250000,
              interval: 50000,
              splitLine: { lineStyle: { color: PALETTE.grid, type: "dashed" } },
              axisLabel: {
                color: PALETTE.label,
                fontSize: 11,
                formatter: function (v) { return v === 0 ? "0" : (v / 1000) + "k"; }
              }
            },
            series: [
              {
                name: "文档阶段",
                type: "bar",
                color: PALETTE.teal,
                barMaxWidth: 46,
                data: values.slice(0, 5).concat([null, null]),
                barGap: "-100%",
                label: {
                  show: true,
                  position: "top",
                  color: PALETTE.label,
                  fontSize: 10.5,
                  fontFamily: "monospace",
                  formatter: function (p) { return p.value ? fmtInt(p.value) : ""; }
                },
                itemStyle: { borderRadius: [6, 6, 0, 0] }
              },
              {
                name: "切片对照",
                type: "bar",
                barMaxWidth: 46,
                color: PALETTE.indigo,
                data: [null, null, null, null, null].concat(values.slice(5)),
                label: {
                  show: true,
                  position: "top",
                  color: PALETTE.label,
                  fontSize: 10.5,
                  fontFamily: "monospace",
                  formatter: function (p) { return p.value ? fmtInt(p.value) : ""; }
                },
                itemStyle: { borderRadius: [6, 6, 0, 0] }
              }
            ]
          });
        }

        // Chart 2: Cluster size histogram (log axis base 10)
        const cHist = getChart("chart-cluster-hist");
        if (cHist) {
          const keys = Object.keys(s2.cluster_size_histogram).map(Number).sort(function (a, b) { return a - b; });
          const counts = keys.map(function (k) { return s2.cluster_size_histogram[String(k)]; });
          cHist.setOption({
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              formatter: function (params) {
                const p = params[0];
                const share = ((p.value / s2.cluster_count) * 100).toFixed(2);
                return "簇规模：<strong>" + p.name + " 篇</strong><br/>簇数量：" + fmtInt(p.value) + "<br/>占比：" + share + "%";
              }
            },
            grid: { top: 72, left: 60, right: 18, bottom: 48 },
            xAxis: {
              type: "category",
              name: "篇/簇",
              nameLocation: "middle",
              nameGap: 28,
              nameTextStyle: { color: PALETTE.muted, fontSize: 11.5 },
              data: keys.map(String),
              axisLine: { lineStyle: { color: PALETTE.axis } },
              axisLabel: { color: PALETTE.label, fontSize: 11 }
            },
            yAxis: {
              type: "log",
              logBase: 10,
              min: 0.5,
              max: 100000,
              name: "簇频次 (对数)",
              nameGap: 14,
              nameTextStyle: { color: PALETTE.muted, fontSize: 11.5, align: "left" },
              splitLine: { lineStyle: { color: PALETTE.grid, type: "dashed" } },
              axisLabel: {
                color: PALETTE.label,
                fontSize: 11,
                formatter: function (v) {
                  if (v < 1) return "";
                  return v >= 1000 ? (v / 1000) + "k" : String(v);
                }
              }
            },
            series: [
              {
                name: "簇频次",
                type: "bar",
                barMaxWidth: 26,
                itemStyle: {
                  borderRadius: [5, 5, 0, 0],
                  color: function (params) {
                    const size = keys[params.dataIndex];
                    if (size === 1) return PALETTE.sky;
                    if (size === 2) return PALETTE.teal;
                    if (size <= 6) return PALETTE.indigo;
                    return PALETTE.coral;
                  }
                },
                label: {
                  show: true,
                  position: "top",
                  color: PALETTE.label,
                  fontSize: 9.5,
                  fontFamily: "monospace",
                  formatter: function (p) {
                    return p.value >= 1000 ? (p.value / 1000).toFixed(1) + "k" : String(p.value);
                  }
                },
                data: counts
              }
            ]
          });
        }
      }

      function renderEval(mode) {
        currentEvalMode = mode;
        const block = getEvalBlock(mode);
        const ov = block.overall;
        const stats = block.statistics;
        const ps = stats.primary_summary;
        const boot = stats.bootstrap;

        document.getElementById("eval-mode-chip").textContent = mode;
        document.getElementById("chip-boot-n").textContent = fmtInt(boot.n_resamples) + " 次分层重抽样";
        document.getElementById("eval-role-note").textContent =
          mode === "hybrid"
            ? "当前为预设主实验通道（RRF k=60, 候选上限 100），正式假设检验结论仅基于此模式。"
            : "当前为探索性单通道诊断模式（" + mode + "），仅用于解释检索行为，不替代 hybrid 主假设结论。";

        const verdictChip = document.getElementById("verdict-chip");
        const verdictTitle = document.getElementById("verdict-title");
        const verdictBody = document.getElementById("verdict-body");
        const verdictStrip = document.getElementById("verdict-strip");

        if (mode === "hybrid") {
          verdictTitle.textContent = "预设主指标判定：Hybrid Recall@5（正式假设检验）";
          verdictChip.textContent = "verdict = " + stats.verdict;
          verdictChip.className = "chip chip-indigo";
          verdictBody.textContent =
            "在 240 道冻结配对查询上，Recall@5 由 v1_raw 的 " + fmtPct(ov.recall_at_5.a_raw) +
            " 变为 v2_curated 的 " + fmtPct(ov.recall_at_5.b_curated) +
            "（Δ = " + fmtPP(ps.delta_b_minus_a) + "，95% Bootstrap CI [" + fmtPP(ps.ci95_low) + ", " + fmtPP(ps.ci95_high) +
            "]，Holm p = " + fmtP(ps.holm_p) + "），无充足统计证据表明召回率上升。不事后更换主指标；同时需如实权衡：Top-5 重复污染 Dup@5 下降 " +
            fmtNum(Math.abs(ov.dup_at_5.delta_b_minus_a) * 100, 2) + " pp、索引体积减少 " +
            fmtPct(SNAP.index.index_volume_compression_ratio) + "、离线 p95 延迟降低 " +
            fmtNum(Math.abs(ov.latency_p95_ms.delta_b_minus_a), 2) + " ms，但 MRR@10（" +
            fmtPP(ov.mrr_at_10.delta_b_minus_a) + ", Holm p = " +
            fmtP(stats.tests.mrr_at_10.holm_p) + "）与 NDCG@10（" +
            fmtPP(ov.ndcg_at_10.delta_b_minus_a) + ", Holm p = " +
            fmtP(stats.tests.ndcg_at_10.holm_p) + "）显著下降。";
        } else {
          verdictTitle.textContent = "诊断通道观察：" + mode.toUpperCase() + " Recall@5（探索性）";
          verdictChip.textContent = "diagnostic · " + stats.verdict;
          verdictChip.className = "chip chip-amber";
          verdictBody.textContent =
            mode === "dense"
              ? "纯稠密检索受 128 维本地 TF-IDF+SVD 表征上限约束，Recall@5 绝对值偏低（" +
                fmtPct(ov.recall_at_5.a_raw) + " → " + fmtPct(ov.recall_at_5.b_curated) +
                "，Δ = " + fmtPP(ov.recall_at_5.delta_b_minus_a) + "，McNemar p = " + fmtP(stats.tests.hit_at_5.p_value) +
                "）；去重后 Dup@5 由 " + fmtPct(ov.dup_at_5.a_raw) + " 降至 " + fmtPct(ov.dup_at_5.b_curated) +
                "（" + fmtPP(ov.dup_at_5.delta_b_minus_a) + "），MRR@10 与 NDCG@10 呈现探索性正向变化。"
              : "纯 BM25 词频匹配在冻结词项查询上接近饱和（Recall@5 双方均为 " + fmtPct(ov.recall_at_5.b_curated) +
                "），未出现召回差异；治理后 Dup@5 由 " + fmtPct(ov.dup_at_5.a_raw) + " 降至 " + fmtPct(ov.dup_at_5.b_curated) +
                "（" + fmtPP(ov.dup_at_5.delta_b_minus_a) + "），离线 p95 延迟由 " +
                fmtNum(ov.latency_p95_ms.a_raw, 2) + " ms 降至 " + fmtNum(ov.latency_p95_ms.b_curated, 2) + " ms。";
        }

        const idxDeltaMB = (SNAP.index.v2_curated.index_bytes - SNAP.index.v1_raw.index_bytes) / 1e6;
        verdictStrip.innerHTML = "";
        [
          ["Recall@5 (A → B)", fmtPct(ov.recall_at_5.a_raw) + " → " + fmtPct(ov.recall_at_5.b_curated)],
          ["Dup@5 (A → B)", fmtPct(ov.dup_at_5.a_raw) + " → " + fmtPct(ov.dup_at_5.b_curated)],
          ["索引体积压缩", fmtPct(SNAP.index.index_volume_compression_ratio) + " (" + (idxDeltaMB < 0 ? "−" : "+") + Math.abs(idxDeltaMB).toFixed(2) + " MB)"],
          ["离线 p95 延迟", fmtNum(ov.latency_p95_ms.a_raw, 2) + " → " + fmtNum(ov.latency_p95_ms.b_curated, 2) + " ms"],
          ["空结果率", fmtPct(ov.empty_result_rate.b_curated)]
        ].forEach(function (pair) {
          const sp = document.createElement("span");
          sp.appendChild(document.createTextNode(pair[0] + "："));
          sp.appendChild(el("strong", "", pair[1]));
          verdictStrip.appendChild(sp);
        });

        // Chart 1: Grouped metric bars (0..100%)
        const metricKeys = ["recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10", "ndcg_at_10", "dup_at_5"];
        const cBars = getChart("chart-eval-bars");
        if (cBars) {
          cBars.setOption({
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              formatter: function (params) {
                const lines = ["<strong>" + params[0].axisValue + " (" + mode + ")</strong>"];
                params.forEach(function (p) {
                  lines.push(p.marker + p.seriesName + "：" + Number(p.value).toFixed(2) + "%");
                });
                const d = params[1].value - params[0].value;
                lines.push("差值 B − A：" + (Math.abs(d) < 1e-6 ? "0" : (d > 0 ? "+" : "") + d.toFixed(2) + " pp"));
                return lines.join("<br/>");
              }
            },
            legend: {
              top: 6,
              right: 10,
              itemWidth: 12,
              itemHeight: 10,
              textStyle: { color: PALETTE.label, fontSize: 11.5 },
              data: ["v1_raw (未治理)", "v2_curated (治理后)"]
            },
            grid: { top: 72, left: 50, right: 14, bottom: 44 },
            xAxis: {
              type: "category",
              data: metricKeys.map(function (k) { return METRIC_LABELS[k]; }),
              axisLine: { lineStyle: { color: PALETTE.axis } },
              axisLabel: { color: PALETTE.label, fontSize: 11, interval: 0 }
            },
            yAxis: {
              type: "value",
              name: "百分比 (%)",
              nameGap: 14,
              nameTextStyle: { color: PALETTE.muted, fontSize: 11.5, align: "left" },
              min: 0,
              max: 100,
              interval: 20,
              splitLine: { lineStyle: { color: PALETTE.grid, type: "dashed" } },
              axisLabel: { color: PALETTE.label, fontSize: 11, formatter: "{value}%" }
            },
            series: [
              {
                name: "v1_raw (未治理)",
                type: "bar",
                barMaxWidth: 26,
                barGap: "30%",
                color: PALETTE.coral,
                itemStyle: { borderRadius: [5, 5, 0, 0] },
                label: {
                  show: true,
                  position: "top",
                  color: "#B45309",
                  fontSize: 9.5,
                  fontFamily: "monospace",
                  formatter: function (p) { return Number(p.value).toFixed(1); }
                },
                data: metricKeys.map(function (k) { return Number((ov[k].a_raw * 100).toFixed(2)); })
              },
              {
                name: "v2_curated (治理后)",
                type: "bar",
                barMaxWidth: 26,
                color: PALETTE.teal,
                itemStyle: { borderRadius: [5, 5, 0, 0] },
                label: {
                  show: true,
                  position: "top",
                  color: "#0F766E",
                  fontSize: 9.5,
                  fontFamily: "monospace",
                  formatter: function (p) { return Number(p.value).toFixed(1); }
                },
                data: metricKeys.map(function (k) { return Number((ov[k].b_curated * 100).toFixed(2)); })
              }
            ]
          });
        }

        // Chart 2: Forest plot (percentage-point metrics only; latency p95 in caption)
        const forestOrder = ["dup_at_5", "ndcg_at_10", "mrr_at_10", "recall_at_10", "recall_at_5", "recall_at_1"];
        const fData = forestOrder.map(function (k, idx) {
          const iv = boot.intervals[k];
          return {
            key: k,
            label: METRIC_LABELS[k],
            yIdx: idx,
            pt: iv.delta_b_minus_a * 100,
            lo: iv.ci95_low * 100,
            hi: iv.ci95_high * 100
          };
        });

        let xMin = -40;
        let xMax = 20;
        const minLo = Math.min.apply(null, fData.map(function (d) { return d.lo; }));
        const maxHi = Math.max.apply(null, fData.map(function (d) { return d.hi; }));
        if (minLo < -40) xMin = -50;
        if (maxHi > 20) xMax = 30;
        if (mode !== "hybrid" && maxHi < 10) xMax = 10;

        document.getElementById("forest-sub").textContent =
          "B − A 点估计及 95% 置信区间（" + boot.method + "，seed=" + boot.seed + "，单位：pp）";
        const latIv = boot.intervals.latency_p95_ms;
        document.getElementById("forest-latency-note").textContent =
          "延迟指标单独以毫秒报告（不与百分比混轴）：离线评测 Latency p95 Δ(B−A) = " +
          fmtNum(latIv.delta_b_minus_a, 2) + " ms，95% CI [" +
          fmtNum(latIv.ci95_low, 2) + ", " + fmtNum(latIv.ci95_high, 2) + "] ms。";

        function pointColor(d) {
          if (d.key === "dup_at_5") return d.hi < 0 ? PALETTE.teal : PALETTE.indigo;
          if (d.lo > 0) return PALETTE.sky;
          if (d.hi < 0) return PALETTE.rose;
          return PALETTE.indigo;
        }

        const cForest = getChart("chart-forest");
        if (cForest) {
          cForest.setOption({
            tooltip: {
              trigger: "item",
              formatter: function (params) {
                const d = fData[params.dataIndex];
                if (!d) return "";
                const sPt = Math.abs(d.pt) < 1e-6 ? "0 pp" : (d.pt > 0 ? "+" : "") + d.pt.toFixed(2) + " pp";
                return "<strong>" + d.label + " (" + mode + ")</strong><br/>" +
                  "点估计 B − A：" + sPt + "<br/>" +
                  "95% CI：[" + d.lo.toFixed(2) + ", " + d.hi.toFixed(2) + "] pp";
              }
            },
            grid: { top: 68, left: 86, right: 28, bottom: 48 },
            xAxis: {
              type: "value",
              name: "B − A 差值 (pp)",
              nameLocation: "middle",
              nameGap: 28,
              nameTextStyle: { color: PALETTE.muted, fontSize: 11.5 },
              min: xMin,
              max: xMax,
              interval: 10,
              splitLine: { lineStyle: { color: PALETTE.grid, type: "dashed" } },
              axisLabel: { color: PALETTE.label, fontSize: 11, formatter: fmtAxisPP }
            },
            yAxis: {
              type: "category",
              data: fData.map(function (d) { return d.label; }),
              axisLine: { lineStyle: { color: PALETTE.axis } },
              axisLabel: { color: PALETTE.label, fontSize: 11.5, fontWeight: 500 }
            },
            series: [
              {
                name: "95% CI",
                type: "custom",
                renderItem: function (params, api) {
                  const yVal = api.value(0);
                  const lo = api.value(1);
                  const hi = api.value(2);
                  const pt = api.value(3);
                  const pLo = api.coord([lo, yVal]);
                  const pHi = api.coord([hi, yVal]);
                  const pPt = api.coord([pt, yVal]);
                  const col = pointColor(fData[params.dataIndex]);
                  const cap = 6;
                  return {
                    type: "group",
                    children: [
                      {
                        type: "line",
                        shape: { x1: pLo[0], y1: pLo[1], x2: pHi[0], y2: pHi[1] },
                        style: { stroke: col, lineWidth: 2.5 }
                      },
                      {
                        type: "line",
                        shape: { x1: pLo[0], y1: pLo[1] - cap, x2: pLo[0], y2: pLo[1] + cap },
                        style: { stroke: col, lineWidth: 2 }
                      },
                      {
                        type: "line",
                        shape: { x1: pHi[0], y1: pHi[1] - cap, x2: pHi[0], y2: pHi[1] + cap },
                        style: { stroke: col, lineWidth: 2 }
                      },
                      {
                        type: "circle",
                        shape: { cx: pPt[0], cy: pPt[1], r: 5.5 },
                        style: { fill: col, stroke: "#FFFFFF", lineWidth: 1.5 }
                      }
                    ]
                  };
                },
                encode: { y: 0, x: [1, 2, 3] },
                data: fData.map(function (d) { return [d.yIdx, d.lo, d.hi, d.pt]; }),
                markLine: {
                  symbol: ["none", "none"],
                  silent: true,
                  precision: 6,
                  lineStyle: { color: PALETTE.pineDark, type: "dashed", width: 1.5 },
                  label: {
                    show: true,
                    position: "end",
                    color: PALETTE.pineDark,
                    fontSize: 10.5,
                    fontFamily: "monospace",
                    formatter: function () { return "零线 0"; }
                  },
                  data: [{ xAxis: 0 }]
                }
              }
            ]
          });
        }

        // Category breakdown table
        const catBody = document.getElementById("tbody-eval-cats");
        catBody.innerHTML = "";
        Object.keys(CAT_LABELS).forEach(function (ck) {
          const row = block.by_category[ck];
          const tr = document.createElement("tr");
          tr.appendChild(el("td", "", CAT_LABELS[ck] + " (" + ck + ")"));
          tr.appendChild(el("td", "num", String(row.n_queries)));
          ["recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10", "ndcg_at_10", "dup_at_5"].forEach(function (mk) {
            const m = row[mk];
            tr.appendChild(el("td", "num", fmtPct(m.a_raw, 1) + " → " + fmtPct(m.b_curated, 1)));
          });
          catBody.appendChild(tr);
        });

        // Stat tests table
        const tBody = document.getElementById("tbody-stat-tests");
        tBody.innerHTML = "";
        [
          { key: "hit_at_5", label: "Hit@5", metric: ov.recall_at_5 },
          { key: "hit_at_10", label: "Hit@10", metric: ov.recall_at_10 },
          { key: "mrr_at_10", label: "MRR@10", metric: ov.mrr_at_10 },
          { key: "ndcg_at_10", label: "NDCG@10", metric: ov.ndcg_at_10 }
        ].forEach(function (item) {
          const t = stats.tests[item.key];
          const tr = document.createElement("tr");
          tr.appendChild(el("td", "mono", item.label));
          const methodTxt = t.test === "mcnemar_exact_two_sided" ? "McNemar 精确双侧" : "Wilcoxon 精确符号秩";
          tr.appendChild(el("td", "", methodTxt));
          let detail = "";
          if (t.table) {
            detail = "双中 " + t.table.both_hit + " / 仅 A " + t.table.only_a + " / 仅 B " + t.table.only_b + " / 双失 " + t.table.both_miss;
          } else {
            detail = "有效 " + t.n_effective + " 对 (正 " + t.n_positive + " / 负 " + t.n_negative + "), W+=" + trimFloat(t.w_plus, 1) + ", W−=" + trimFloat(t.w_minus, 1);
          }
          tr.appendChild(el("td", "mono", detail));
          tr.appendChild(el("td", "num", fmtPP(item.metric.delta_b_minus_a)));
          tr.appendChild(el("td", "num", fmtP(t.p_value)));
          tr.appendChild(el("td", "num", fmtP(t.holm_p)));
          const badgeTd = document.createElement("td");
          const sigChip = el("span", "chip " + (t.significant ? "chip-rose" : "chip-teal"), t.significant ? "显著" : "不显著");
          badgeTd.appendChild(sigChip);
          tr.appendChild(badgeTd);
          tBody.appendChild(tr);
        });
      }

      function renderBenchmark() {
        const idx = SNAP.index;
        const ad = idx.adapter;
        const bench = SNAP.benchmark;
        const proto = bench.protocol;

        const pgBanner = document.getElementById("pg-banner");
        const pgBannerTitle = document.getElementById("pg-banner-title");
        const pgAdapterChip = document.getElementById("pg-adapter-chip");
        const degradedDisplay = ad.degraded_reason === null || ad.degraded_reason === undefined ? "null" : ad.degraded_reason;
        pgAdapterChip.textContent = ad.adapter + " · PG " + ad.pg_version;

        if (ad.has_vector === true) {
          pgBanner.className = "banner banner-teal";
          pgBannerTitle.textContent = "PostgreSQL " + ad.pg_version + " 适配状态：pgvector HNSW 存储已启用";
          pgAdapterChip.className = "chip chip-teal";
          document.getElementById("pg-banner-body").textContent =
            "当前快照探测到 PostgreSQL " + ad.pg_version + " + pgvector HNSW / pg_trgm 扩展探测已启用（vector_cosine_ops, m=16, ef_construction=64, ef_search=100），" +
            "has_vector = " + ad.has_vector + "、has_pg_trgm = " + ad.has_pg_trgm + "、degraded_reason = " + degradedDisplay +
            "。PostgreSQL HNSW 单列用于向量存储与建索引（HNSW 查询路径由 tests/test_postgres_integration.py 验证）；下方 6 组合 10 并发压测运行于本地 FastAPI 服务（稠密通道精确点积，Hybrid 融合 BM25/RRF），未评估在线 HNSW 近似查询延迟或召回。若部署环境缺少 vector 扩展，系统仍自动兼容回退至标准数组表。";
        } else {
          pgBanner.className = "banner banner-amber";
          pgBannerTitle.textContent = "PostgreSQL " + ad.pg_version + " 适配状态（数组回退模式）";
          pgAdapterChip.className = "chip chip-amber";
          document.getElementById("pg-banner-body").textContent =
            "当前快照连接的 PostgreSQL " + ad.pg_version + " 实例未安装 pgvector 扩展（has_vector = " + ad.has_vector +
            "，pg_trgm = " + ad.has_pg_trgm + "），系统依据探测结果切换至标准 DOUBLE PRECISION[] 数组回退表并附带 128 维有限值 CHECK 约束（degraded_reason = " +
            degradedDisplay + "）。仓库内 compose.yaml 与 GitHub Actions CI 默认使用 pgvector/pgvector:pg18 镜像运行 HNSW 索引（m=16, ef_construction=64）。";
        }

        const strip = document.getElementById("pg-banner-strip");
        strip.innerHTML = "";
        [
          ["adapter", ad.adapter],
          ["pg_version", ad.pg_version],
          ["has_vector", String(ad.has_vector)],
          ["has_pg_trgm", String(ad.has_pg_trgm)],
          ["degraded_reason", degradedDisplay]
        ].forEach(function (pair) {
          const sp = document.createElement("span");
          sp.appendChild(document.createTextNode(pair[0] + " = "));
          sp.appendChild(el("strong", "", pair[1]));
          strip.appendChild(sp);
        });

        document.getElementById("bench-proto-chip").textContent =
          "并发 " + proto.concurrency + " · 预热 " + proto.warmup_requests + " / 实测 " + proto.measured_requests;
        document.getElementById("bench-error-chip").textContent =
          "错误 " + bench.total_errors + " · 串读 " + bench.total_version_mismatches;
        document.getElementById("bench-env-sub").textContent =
          "测试环境：Python " + bench.environment.python_version + " · " + bench.environment.platform +
          " · " + bench.environment.cpu_count + " 核 · seed=" + proto.seed + " · " + proto.combinations_tested + " 组合";

        // Bench table
        const bBody = document.getElementById("tbody-bench");
        bBody.innerHTML = "";
        bench.results.forEach(function (r) {
          const tr = document.createElement("tr");
          const vTd = document.createElement("td");
          vTd.appendChild(el("span", "chip " + (r.corpus_version === "curated" ? "chip-teal" : "chip-coral"), r.corpus_version));
          tr.appendChild(vTd);
          tr.appendChild(el("td", "mono", r.mode));
          tr.appendChild(el("td", "num", String(r.concurrency)));
          tr.appendChild(el("td", "num", fmtNum(r.p50_ms, 2)));
          tr.appendChild(el("td", "num", fmtNum(r.p95_ms, 2)));
          tr.appendChild(el("td", "num", fmtNum(r.p99_ms, 2)));
          tr.appendChild(el("td", "num", fmtNum(r.rps, 2)));
          tr.appendChild(el("td", "num", fmtPct(r.error_rate, 1)));
          tr.appendChild(el("td", "num", String(r.version_mismatch_count)));
          bBody.appendChild(tr);
        });

        const combos = ["raw_dense", "curated_dense", "raw_bm25", "curated_bm25", "raw_hybrid", "curated_hybrid"];
        const rMap = {};
        bench.results.forEach(function (r) { rMap[r.corpus_version + "_" + r.mode] = r; });
        const labels = combos.map(function (k) {
          const parts = k.split("_");
          return parts[0] + "\n" + parts[1];
        });

        const maxLat = Math.max.apply(null, bench.results.map(function (r) { return r.p99_ms; }));
        const latStep = maxLat > 400 ? 150 : 60;
        const latMax = Math.ceil((maxLat * 1.04) / latStep) * latStep;

        // Chart 1: Latency p50 / p95 / p99
        const cLat = getChart("chart-bench-latency");
        if (cLat) {
          cLat.setOption({
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              formatter: function (params) {
                const lines = ["<strong>" + params[0].axisValue.replace(/\n/g, " · ") + "</strong>"];
                params.forEach(function (p) {
                  lines.push(p.marker + p.seriesName + "：" + Number(p.value).toFixed(2) + " ms");
                });
                return lines.join("<br/>");
              }
            },
            legend: {
              top: 6,
              right: 10,
              itemWidth: 12,
              itemHeight: 10,
              textStyle: { color: PALETTE.label, fontSize: 11.5 },
              data: ["p50 延迟", "p95 延迟", "p99 延迟"]
            },
            grid: { top: 72, left: 56, right: 16, bottom: 48 },
            xAxis: {
              type: "category",
              data: labels,
              axisLine: { lineStyle: { color: PALETTE.axis } },
              axisLabel: { color: PALETTE.label, fontSize: 11, lineHeight: 14 }
            },
            yAxis: {
              type: "value",
              name: "延迟 (ms)",
              nameGap: 14,
              nameTextStyle: { color: PALETTE.muted, fontSize: 11.5, align: "left" },
              max: latMax,
              interval: latStep,
              splitLine: { lineStyle: { color: PALETTE.grid, type: "dashed" } },
              axisLabel: { color: PALETTE.label, fontSize: 11 }
            },
            series: [
              {
                name: "p50 延迟",
                type: "bar",
                barMaxWidth: 18,
                barGap: "30%",
                color: PALETTE.sky,
                itemStyle: { borderRadius: [4, 4, 0, 0] },
                data: combos.map(function (k) { return Number(rMap[k].p50_ms.toFixed(2)); })
              },
              {
                name: "p95 延迟",
                type: "bar",
                barMaxWidth: 18,
                color: PALETTE.amber,
                itemStyle: { borderRadius: [4, 4, 0, 0] },
                data: combos.map(function (k) { return Number(rMap[k].p95_ms.toFixed(2)); })
              },
              {
                name: "p99 延迟",
                type: "bar",
                barMaxWidth: 18,
                color: PALETTE.rose,
                itemStyle: { borderRadius: [4, 4, 0, 0] },
                data: combos.map(function (k) { return Number(rMap[k].p99_ms.toFixed(2)); })
              }
            ]
          });
        }

        const maxRps = Math.max.apply(null, bench.results.map(function (r) { return r.rps; }));
        const rpsStep = maxRps > 200 ? 60 : 30;
        const rpsMax = Math.ceil((maxRps * 1.1) / rpsStep) * rpsStep;

        // Chart 2: RPS comparison (raw vs curated by mode)
        const modeKeys = ["dense", "bm25", "hybrid"];
        const cRps = getChart("chart-bench-rps");
        if (cRps) {
          cRps.setOption({
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              formatter: function (params) {
                const rawV = params[0].value;
                const curV = params[1].value;
                const gain = (((curV - rawV) / rawV) * 100).toFixed(1);
                return "<strong>" + params[0].axisValue.toUpperCase() + " 模式</strong><br/>" +
                  params[0].marker + "raw：" + Number(rawV).toFixed(2) + " RPS<br/>" +
                  params[1].marker + "curated：" + Number(curV).toFixed(2) + " RPS<br/>" +
                  "吞吐提升：+" + gain + "%";
              }
            },
            legend: {
              top: 6,
              right: 10,
              itemWidth: 12,
              itemHeight: 10,
              textStyle: { color: PALETTE.label, fontSize: 11.5 },
              data: ["v1_raw", "v2_curated"]
            },
            grid: { top: 72, left: 56, right: 18, bottom: 42 },
            xAxis: {
              type: "category",
              data: ["dense", "bm25", "hybrid"],
              axisLine: { lineStyle: { color: PALETTE.axis } },
              axisLabel: { color: PALETTE.label, fontSize: 12, fontFamily: "monospace" }
            },
            yAxis: {
              type: "value",
              name: "吞吐 (RPS)",
              nameGap: 14,
              nameTextStyle: { color: PALETTE.muted, fontSize: 11.5, align: "left" },
              max: rpsMax,
              interval: rpsStep,
              splitLine: { lineStyle: { color: PALETTE.grid, type: "dashed" } },
              axisLabel: { color: PALETTE.label, fontSize: 11 }
            },
            series: [
              {
                name: "v1_raw",
                type: "bar",
                barMaxWidth: 42,
                barGap: "30%",
                color: PALETTE.coral,
                itemStyle: { borderRadius: [6, 6, 0, 0] },
                label: {
                  show: true,
                  position: "top",
                  color: "#C2410C",
                  fontSize: 11,
                  fontFamily: "monospace",
                  formatter: function (p) { return Number(p.value).toFixed(1); }
                },
                data: modeKeys.map(function (m) { return Number(rMap["raw_" + m].rps.toFixed(2)); })
              },
              {
                name: "v2_curated",
                type: "bar",
                barMaxWidth: 42,
                color: PALETTE.teal,
                itemStyle: { borderRadius: [6, 6, 0, 0] },
                label: {
                  show: true,
                  position: "top",
                  color: "#0F766E",
                  fontSize: 11,
                  fontFamily: "monospace",
                  formatter: function (p) { return Number(p.value).toFixed(1); }
                },
                data: modeKeys.map(function (m) { return Number(rMap["curated_" + m].rps.toFixed(2)); })
              }
            ]
          });
        }

        // Model / Index / Incremental KV cards
        const mdl = idx.model;
        fillKv("model-kv", [
          ["模型编号", mdl.model_id],
          ["架构类型", mdl.type],
          ["向量维度", String(mdl.embed_dim)],
          ["词表规模", fmtInt(mdl.vocab_size) + " (上限 " + fmtInt(mdl.max_features) + ")"],
          ["min_df / svd_n_iter", mdl.min_df + " / " + mdl.svd_n_iter],
          ["训练样本数 / 种子", fmtInt(mdl.train_doc_count) + " / " + mdl.seed],
          ["训练样本摘要", mdl.train_sample_digest]
        ]);

        fillKv("index-kv", [
          ["v1_raw 切片 / 体积", fmtInt(idx.v1_raw.chunk_count) + " / " + fmtMB(idx.v1_raw.index_bytes, 2)],
          ["v2_curated 切片 / 体积", fmtInt(idx.v2_curated.chunk_count) + " / " + fmtMB(idx.v2_curated.index_bytes, 2)],
          ["总索引压缩率", fmtPct(idx.index_volume_compression_ratio)],
          ["raw BM25 非零项 / 体积", fmtInt(idx.v1_raw.bm25.nnz) + " / " + fmtMB(idx.v1_raw.bm25.byte_size, 2)],
          ["curated BM25 非零项 / 体积", fmtInt(idx.v2_curated.bm25.nnz) + " / " + fmtMB(idx.v2_curated.bm25.byte_size, 2)],
          ["BM25 参数 (k1 / b)", idx.v2_curated.bm25.k1 + " / " + idx.v2_curated.bm25.b],
          ["零向量计数 (raw / curated)", idx.v1_raw.zero_vector_count + " / " + idx.v2_curated.zero_vector_count]
        ]);

        const inc = idx.incremental;
        fillKv("inc-kv", [
          ["双视图新增总行数", fmtInt(inc.added_rows)],
          ["raw / curated 新增切片", fmtInt(inc.added_raw_chunks) + " / " + fmtInt(inc.added_curated_chunks)],
          ["重切片文档数", fmtInt(inc.rechunked_docs)],
          ["独立内容嵌入计算", fmtInt(inc.recomputed_embeddings)],
          ["首轮缓存命中 / 命中率", fmtInt(inc.cache_hits) + " / " + fmtPct(inc.cache_hit_ratio)],
          ["前序快照墓碑 (raw)", fmtInt(inc.tombstoned_raw_chunks)],
          ["前序快照墓碑 (curated)", fmtInt(inc.tombstoned_curated_chunks)]
        ]);
      }

      function fillKv(id, pairs) {
        const dl = document.getElementById(id);
        dl.innerHTML = "";
        pairs.forEach(function (pair) {
          dl.appendChild(el("dt", "", pair[0]));
          dl.appendChild(el("dd", "", pair[1]));
        });
      }

      function renderWorkbenchMeta() {
        const ev = SNAP.evaluation;
        const qs = ev.query_set_summary;
        fillKv("audit-kv", [
          ["schema_version", SNAP.schema_version],
          ["release_id", SNAP.release_id],
          ["mode", SNAP.mode],
          ["eval_run_id", ev.eval_run_id],
          ["query_set_hash", qs.query_set_hash],
          ["评测总题数 / 唯一实体", qs.total_queries + " / " + qs.unique_entities],
          ["zero_8gram_overlap", String(qs.leakage_checks.zero_8gram_overlap)],
          ["no_full_title_leak", String(qs.leakage_checks.no_full_title_leak)],
          ["no_arxiv_id_leak", String(qs.leakage_checks.no_arxiv_id_leak)],
          ["评测总耗时", fmtNum(ev.timings_sec.total_eval_sec, 2) + " s"]
        ]);

        const limList = document.getElementById("limitation-list");
        limList.innerHTML = "";
        (ev.limitations || []).forEach(function (text) {
          limList.appendChild(el("li", "", text));
        });
      }

      function updateModeUI(isOnline, health) {
        apiOnline = isOnline;
        const pill = document.getElementById("mode-pill");
        const label = document.getElementById("mode-label");
        const retryBtn = document.getElementById("btn-retry-health");
        const wbChip = document.getElementById("wb-status-chip");
        const wbBody = document.getElementById("wb-banner-body");
        const liveCard = document.getElementById("wb-live-card");
        const offGuide = document.getElementById("wb-offline-guide");

        if (isOnline) {
          pill.classList.add("online");
          label.textContent = "在线 API 模式（实时双版检索对照）";
          retryBtn.style.display = "none";
          wbChip.className = "chip chip-teal";
          wbChip.textContent = "已连接 · " + (health && health.release_id ? health.release_id : "ok");
          wbBody.textContent = "已同源探测到运行中的 FastAPI 服务（适配器：" +
            (health && health.adapter ? health.adapter : SNAP.index.adapter.adapter) +
            "），下方支持输入任意查询并排对照 raw 与 curated 的返回结果、耗时及 Top-5 重复污染。";
          liveCard.style.display = "block";
          offGuide.style.display = "none";
        } else {
          pill.classList.remove("online");
          label.textContent = "离线快照模式（静态交互）";
          retryBtn.style.display = (window.location.protocol === "http:" || window.location.protocol === "https:") ? "inline-flex" : "none";
          wbChip.className = "chip chip-amber";
          wbChip.textContent = window.location.protocol === "file:" ? "file:// 离线快照" : "未探测到同源 API";
          wbBody.textContent = "当前页面读取自编译内联快照，全部四阶段治理审计、240 题统计检验与 6 组合并发压测图表均可离线交互。如需实时查询对照，请通过 FastAPI 托管本页面。";
          liveCard.style.display = "none";
          offGuide.style.display = "block";
        }
      }

      function probeHealthz() {
        if (window.location.protocol !== "http:" && window.location.protocol !== "https:") {
          updateModeUI(false, null);
          return;
        }
        const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
        const timer = ctrl ? setTimeout(function () { ctrl.abort(); }, 1500) : null;
        fetch("/healthz", {
          method: "GET",
          headers: { Accept: "application/json" },
          signal: ctrl ? ctrl.signal : undefined
        })
          .then(function (resp) {
            if (!resp.ok) throw new Error("HTTP " + resp.status);
            return resp.json();
          })
          .then(function (data) {
            if (data && data.status === "ok" && data.index_ready) {
              updateModeUI(true, data);
            } else {
              updateModeUI(false, data);
            }
          })
          .catch(function () {
            updateModeUI(false, null);
          })
          .finally(function () {
            if (timer) clearTimeout(timer);
          });
      }

      function calcDupAt5(results) {
        const m = Math.min(5, results.length);
        if (m === 0) return 0;
        const seen = new Set();
        for (let i = 0; i < m; i++) seen.add(results[i].canonical_doc_id);
        return (m - seen.size) / m;
      }

      function renderHits(containerId, chipId, resp) {
        const box = document.getElementById(containerId);
        const chip = document.getElementById(chipId);
        const dup5 = calcDupAt5(resp.results);
        chip.textContent = resp.actual_mode + " · " + fmtNum(resp.latency_ms, 1) + " ms · Dup@5=" + fmtPct(dup5, 0);
        box.innerHTML = "";
        if (!resp.results.length) {
          box.appendChild(el("div", "note-foot", "无命中结果。"));
          return;
        }
        resp.results.forEach(function (hit) {
          const item = el("div", "hit-item");
          const meta = el("div", "hit-meta");
          meta.appendChild(el("span", "", "#" + hit.rank + " · score=" + Number(hit.score).toFixed(4)));
          meta.appendChild(el("span", "", hit.canonical_doc_id));
          item.appendChild(meta);
          item.appendChild(el("div", "hit-title", hit.title));
          item.appendChild(el("div", "hit-snippet", hit.snippet));
          box.appendChild(item);
        });
      }

      function switchTab(tab) {
        if (!VIEW_META[tab]) return;
        currentTab = tab;
        document.querySelectorAll(".nav-btn").forEach(function (btn) {
          const active = btn.getAttribute("data-tab") === tab;
          btn.classList.toggle("active", active);
          btn.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".view-panel").forEach(function (panel) {
          panel.classList.toggle("active", panel.id === "panel-" + tab);
        });
        document.getElementById("view-title").textContent = VIEW_META[tab].title;
        document.getElementById("view-desc").textContent = VIEW_META[tab].desc;
        requestAnimationFrame(function () {
          if (tab === "overview") renderOverview();
          if (tab === "eval") renderEval(currentEvalMode);
          if (tab === "benchmark") renderBenchmark();
          resizeVisibleCharts();
        });
      }

      document.querySelectorAll(".nav-btn").forEach(function (btn) {
        btn.addEventListener("click", function () {
          switchTab(btn.getAttribute("data-tab"));
        });
      });

      document.querySelectorAll(".seg-btn").forEach(function (btn) {
        btn.addEventListener("click", function () {
          const m = btn.getAttribute("data-eval-mode");
          document.querySelectorAll(".seg-btn").forEach(function (b) {
            b.classList.toggle("active", b.getAttribute("data-eval-mode") === m);
          });
          renderEval(m);
          requestAnimationFrame(resizeVisibleCharts);
        });
      });

      document.getElementById("btn-retry-health").addEventListener("click", probeHealthz);

      document.getElementById("search-form").addEventListener("submit", function (evt) {
        evt.preventDefault();
        if (!apiOnline) return;
        const errBox = document.getElementById("search-error");
        errBox.style.display = "none";
        const query = (document.getElementById("search-query").value || "").trim();
        if (!query || query.length > 1000) {
          errBox.textContent = "查询长度需在 1 至 1000 个非空白字符之间。";
          errBox.style.display = "block";
          return;
        }
        const mode = document.getElementById("search-mode").value;
        const topK = Number(document.getElementById("search-topk").value) || 10;
        const submitBtn = document.getElementById("search-submit");
        submitBtn.disabled = true;
        submitBtn.textContent = "检索中...";

        function postOne(corpusVersion) {
          return fetch("/v1/retrieval/search", {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "application/json" },
            body: JSON.stringify({ query: query, corpus_version: corpusVersion, mode: mode, top_k: topK })
          }).then(function (r) {
            if (!r.ok) throw new Error(corpusVersion + " 请求失败 (HTTP " + r.status + ")");
            return r.json();
          });
        }

        Promise.all([postOne("raw"), postOne("curated")])
          .then(function (pair) {
            renderHits("raw-results", "raw-meta-chip", pair[0]);
            renderHits("cur-results", "cur-meta-chip", pair[1]);
          })
          .catch(function (err) {
            errBox.textContent = String(err.message || err);
            errBox.style.display = "block";
          })
          .finally(function () {
            submitBtn.disabled = false;
            submitBtn.textContent = "并排检索对比";
          });
      });

      window.addEventListener("resize", function () {
        requestAnimationFrame(resizeVisibleCharts);
      });

      // Initial render
      populateStaticChrome();
      renderOverview();
      renderEval("hybrid");
      renderBenchmark();
      renderWorkbenchMeta();
      probeHealthz();
      requestAnimationFrame(resizeVisibleCharts);
    })();
  </script>
</body>
</html>
"""


def build_portal(snapshot_path: Path, output_path: Path) -> Path:
    """Read portal_snapshot.json and compile single-file portal/index.html."""
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {snapshot_path}")
    raw_text = snapshot_path.read_text(encoding="utf-8")
    snapshot_data = json.loads(raw_text)
    embedded_json = serialize_inline_json(snapshot_data)
    html = HTML_TEMPLATE.replace("__PORTAL_SNAPSHOT_JSON__", embedded_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build single-file ECharts portal HTML from portal_snapshot.json.")
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT, help="Input sanitized snapshot JSON path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output single-file HTML path.")
    args = parser.parse_args()
    out = build_portal(args.snapshot, args.output)
    print(f"Built {out} ({out.stat().st_size:,} bytes) from {args.snapshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
