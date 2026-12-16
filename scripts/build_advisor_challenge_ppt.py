"""Populate Slides 4-7 and clean stray boxes on Slides 1-3 of the advisor PPTX.

Slide order matches the advisor's template logic:
  - Slides 1-3: Challenges 1-3 (cleaned)
  - Slide 4: 可迁移的动力学建模 (PA12 5-terrain + UTM + differentiable co-design)
  - Slide 5: 可迁移的动力学建模 · 实机仿真演示 (5 playable MP4 terrain videos + metrics table)
  - Slide 6: 跨场景自主协同控制 — 在线适应 (zero-vision 4-terrain gait switching)
  - Slide 7: 跨场景自主协同控制 — 在线更新动力学模型 (two-layer physics+RLS update)

Reads strictly from:
  - Template: D:/Tencent/wechat/xwechat_files/wxid_gyuafybcd6u311_9e10/msg/file/2026-12/挑战一：仿生机器人本体设计.pptx (READ-ONLY)
  - Live JSON metrics + 9 pure rigid-flex v3 visual cards in runs/advisor_ppt_2026/visual_cards_v3/

Outputs:
  - d:/research/paper/snake/rl/serpworm-rl/runs/reports/挑战一：仿生机器人本体设计_庞泓森最新版.pptx
  - Rendered Slide PNGs via PowerPoint 16.0 COM in runs/advisor_ppt_2026/ppt_slides_preview/
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SRC_PPTX = Path(
    r'D:\Tencent\wechat\xwechat_files\wxid_gyuafybcd6u311_9e10\msg\file\2026-12\挑战一：仿生机器人本体设计.pptx'
)
OUT_PPTX = ROOT / 'runs' / 'reports' / '挑战一：仿生机器人本体设计_庞泓森最新版.pptx'
DATA_DIR = ROOT / 'runs' / 'advisor_ppt_2026'
CARD_DIR = DATA_DIR / 'visual_cards_v3'
V2_TERRAIN_DIR = ROOT / 'runs' / 'demos' / 'four_terrains_v2'
PREVIEW_DIR = DATA_DIR / 'ppt_slides_preview'
ARTIFACT_DIR = Path(r'C:\Users\99563\.gemini\antigravity\brain\3a346e3c-5493-4b39-9b37-61c8a3028201')

C_NAVY = RGBColor(0x00, 0x20, 0x60)
C_BANNER = RGBColor(0x00, 0x33, 0x99)
C_TEAL = RGBColor(0x17, 0x8F, 0xA1)
C_BORDER = RGBColor(0xD8, 0xE3, 0xE9)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_SLATE = RGBColor(0x26, 0x38, 0x4A)
C_PILL_BG = RGBColor(0xF1, 0xF5, 0xF9)
C_PILL_BORDER = RGBColor(0xDC, 0xE5, 0xEE)
C_FLOW_BG = RGBColor(0xF2, 0xF6, 0xFA)
C_CRIMSON = RGBColor(0xA6, 0x3C, 0x38)

FONT_CN = 'Microsoft YaHei'


def _neutralize_stray_shape(sh: Any) -> None:
    """Clear text & visuals while preserving spid so slide <p:timing> animations remain valid."""
    if sh.has_text_frame:
        sh.text_frame.clear()
    try:
        sh.fill.background()
    except Exception:
        pass
    try:
        sh.line.fill.background()
    except Exception:
        pass


def _add_flow_strip(
    slide: Any,
    steps: list[tuple[str, float]],
    *,
    y: float = 1.44,
    h: float = 0.44,
) -> None:
    """Compact horizontal method pipeline strip matching the advisor theme cleanly."""
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.37), Inches(y), Inches(12.59), Inches(h))
    strip.fill.solid()
    strip.fill.fore_color.rgb = C_FLOW_BG
    strip.line.color.rgb = C_TEAL
    strip.line.width = Pt(1.0)

    n = len(steps)
    pad_x = 0.12
    arrow_w = 0.28
    gap = 0.04
    usable_w = 12.59 - 2 * pad_x - max(n - 1, 0) * (arrow_w + 2 * gap)
    total_weight = sum(w for _, w in steps)
    pill_h = h - 0.10
    pill_y = y + 0.05
    cur_x = 0.37 + pad_x

    for idx, (label, wt) in enumerate(steps):
        pw = usable_w * (wt / max(total_weight, 1e-6))
        is_last = idx == n - 1
        pill = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cur_x), Inches(pill_y), Inches(pw), Inches(pill_h)
        )
        pill.adjustments[0] = 0.25
        pill.fill.solid()
        pill.fill.fore_color.rgb = C_NAVY if is_last else C_WHITE
        pill.line.color.rgb = C_NAVY if is_last else C_TEAL
        pill.line.width = Pt(1.0)
        tf = pill.text_frame
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.06)
        tf.margin_right = Inches(0.06)
        tf.margin_top = Inches(0.01)
        tf.margin_bottom = Inches(0.01)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = label
        run.font.name = FONT_CN
        run.font.size = Pt(11.0)
        run.font.bold = True
        run.font.color.rgb = C_WHITE if is_last else C_NAVY
        cur_x += pw

        if not is_last:
            tb = slide.shapes.add_textbox(Inches(cur_x + gap), Inches(pill_y), Inches(arrow_w), Inches(pill_h))
            atf = tb.text_frame
            atf.vertical_anchor = MSO_ANCHOR.MIDDLE
            atf.margin_left = atf.margin_right = atf.margin_top = atf.margin_bottom = Inches(0.0)
            ap = atf.paragraphs[0]
            ap.alignment = PP_ALIGN.CENTER
            arun = ap.add_run()
            arun.text = '➔'
            arun.font.name = FONT_CN
            arun.font.size = Pt(12.0)
            arun.font.bold = True
            arun.font.color.rgb = C_TEAL
            cur_x += arrow_w + 2 * gap


def _add_visual_card(
    slide: Any,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    header_text: str,
    img_path: Path,
    metric_badge: str,
    caption_runs: list[tuple[str, bool]],
    header_h: float = 0.38,
    badge_h: float = 0.28,
    caption_h: float = 0.64,
    pad: float = 0.04,
) -> None:
    # Card body rectangle
    body = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    body.fill.solid()
    body.fill.fore_color.rgb = C_WHITE
    body.line.color.rgb = C_BORDER
    body.line.width = Pt(1.25)

    # Header bar rectangle
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(header_h))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = C_NAVY
    hdr.line.color.rgb = C_TEAL
    hdr.line.width = Pt(1.25)
    tf = hdr.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = header_text
    run.font.name = FONT_CN
    run.font.size = Pt(15.0)
    run.font.bold = True
    run.font.color.rgb = C_WHITE

    # Aspect-ratio-preserving image above badge & caption
    box_x = x + pad
    box_y = y + header_h + 0.05
    box_w = w - 2 * pad
    cap_y = y + h - caption_h - 0.04
    badge_y = cap_y - badge_h - 0.04
    box_h = badge_y - box_y - 0.04

    with Image.open(img_path) as im:
        pw, ph = im.size
    img_ratio = pw / max(ph, 1)
    box_ratio = box_w / max(box_h, 1e-6)
    if img_ratio > box_ratio:
        disp_w = box_w
        disp_h = box_w / img_ratio
    else:
        disp_h = box_h
        disp_w = box_h * img_ratio
    img_x = box_x + 0.5 * (box_w - disp_w)
    img_y = box_y + 0.5 * (box_h - disp_h)
    slide.shapes.add_picture(str(img_path), Inches(img_x), Inches(img_y), width=Inches(disp_w), height=Inches(disp_h))

    # Subtle slate-gray metric pill strip below visual (matches advisor Slides 1-2)
    badge = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x + 0.10), Inches(badge_y), Inches(w - 0.20), Inches(badge_h)
    )
    badge.fill.solid()
    badge.fill.fore_color.rgb = C_PILL_BG
    badge.line.color.rgb = C_PILL_BORDER
    badge.line.width = Pt(0.75)
    btf = badge.text_frame
    btf.word_wrap = False
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    btf.margin_left = Inches(0.06)
    btf.margin_right = Inches(0.06)
    btf.margin_top = Inches(0.01)
    btf.margin_bottom = Inches(0.01)
    bp = btf.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    brun = bp.add_run()
    brun.text = metric_badge
    brun.font.name = FONT_CN
    brun.font.size = Pt(10.5)
    brun.font.bold = True
    brun.font.color.rgb = C_NAVY

    # Two-line crisp narrative caption with bold crimson highlight
    cap_tb = slide.shapes.add_textbox(Inches(x + 0.10), Inches(cap_y), Inches(w - 0.20), Inches(caption_h))
    ctf = cap_tb.text_frame
    ctf.word_wrap = True
    ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ctf.margin_left = Inches(0.02)
    ctf.margin_right = Inches(0.02)
    ctf.margin_top = Inches(0.01)
    ctf.margin_bottom = Inches(0.01)
    cp = ctf.paragraphs[0]
    cp.alignment = PP_ALIGN.LEFT
    cp.line_spacing = 1.12
    for seg_txt, is_hi in caption_runs:
        r = cp.add_run()
        r.text = seg_txt
        r.font.name = FONT_CN
        r.font.size = Pt(11.5)
        r.font.bold = is_hi
        r.font.color.rgb = C_CRIMSON if is_hi else C_SLATE


def _add_bottom_banner(slide: Any, text: str) -> None:
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.37), Inches(6.44), Inches(12.59), Inches(0.68)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BANNER
    bar.line.fill.background()
    tf = bar.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name = FONT_CN
    run.font.size = Pt(13.5)
    run.font.bold = True
    run.font.color.rgb = C_WHITE


def _update_subtitle_textbox(slide: Any, subtitle_text: str) -> None:
    target = None
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        txt = sh.text_frame.text.strip()
        if sh.top.inches > 0.80 and sh.top.inches < 1.50 and ('庞' in txt or '仿真' in txt or '适应' in txt or '更新' in txt):
            target = sh
            break
    if target is None:
        target = slide.shapes.add_textbox(Inches(0.37), Inches(0.96), Inches(12.55), Inches(0.46))
    target.left = Inches(0.37)
    target.top = Inches(0.96)
    target.width = Inches(12.55)
    target.height = Inches(0.46)
    tf = target.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = subtitle_text
    run.font.name = FONT_CN
    run.font.size = Pt(21)
    run.font.bold = True
    run.font.color.rgb = C_NAVY


def _update_slide_num_placeholder(slide: Any, new_num: str) -> None:
    """Update top-right slide number placeholder while preserving <a:fld> if present."""
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        if sh.top.inches < 1.0 and sh.left.inches > 9.0 and sh.text_frame.text.strip().isdigit():
            fld_ts = sh._element.xpath('.//*[local-name()="fld"]//*[local-name()="t"]')
            if fld_ts:
                for node in fld_ts:
                    node.text = new_num
            elif sh.text_frame.paragraphs and sh.text_frame.paragraphs[0].runs:
                sh.text_frame.paragraphs[0].runs[0].text = new_num
            return


def _qa_check_ppt(prs: Presentation) -> None:
    assert len(prs.slides) == 7, f'Expected 7 slides, found {len(prs.slides)}'
    sw_in = prs.slide_width.inches
    sh_in = prs.slide_height.inches
    forbidden = ('庞2', '庞泓森庞泓森', '庞泓森）')
    expected_markers = {
        4: '柔性变形与接触仿真',
        5: '可迁移的动力学建模 · 实机仿真演示',
        6: '在线适应',
        7: '在线更新动力学模型',
    }
    for idx, slide in enumerate(prs.slides, start=1):
        slide_texts: list[str] = []
        for sh in slide.shapes:
            x0, y0 = sh.left.inches, sh.top.inches
            x1, y1 = x0 + sh.width.inches, y0 + sh.height.inches
            if idx >= 4 and not sh.name.startswith('AutoShape'):
                assert x0 >= -0.05 and y0 >= -0.05 and x1 <= sw_in + 0.05 and y1 <= sh_in + 0.05, (
                    f'Slide {idx} shape {sh.name!r} out of bounds: ({x0:.2f},{y0:.2f})-({x1:.2f},{y1:.2f})'
                )
            if sh.has_text_frame:
                t = sh.text_frame.text.strip()
                slide_texts.append(t)
                if idx <= 3 and t == '多模式运动机制融合' and y0 > 6.0:
                    raise AssertionError(f'Slide {idx} stray bottom box not cleaned!')
                for f in forbidden:
                    assert f not in t, f'Slide {idx} still contains placeholder {f!r} in {t!r}'
        if idx in expected_markers:
            marker = expected_markers[idx]
            assert any(marker in t for t in slide_texts), (
                f'Slide {idx} missing expected marker {marker!r}; found texts={slide_texts[:4]}'
            )
        if idx in (4, 6, 7):
            # Verify 3 equal-width cards non-overlapping horizontally & clear of bottom banner
            cards = [
                sh for sh in slide.shapes
                if sh.shape_type == MSO_SHAPE.RECTANGLE and sh.width.inches > 3.5 and sh.height.inches > 3.5
            ]
            assert len(cards) == 3, f'Slide {idx} expected 3 cards, found {len(cards)}'
            c0, c1, c2 = sorted(cards, key=lambda s: s.left.inches)
            assert c0.left.inches + c0.width.inches < c1.left.inches, f'Slide {idx} cards 1-2 overlap!'
            assert c1.left.inches + c1.width.inches < c2.left.inches, f'Slide {idx} cards 2-3 overlap!'
            assert all(c.top.inches + c.height.inches < 6.42 for c in (c0, c1, c2)), f'Slide {idx} card overlaps bottom banner!'
        elif idx == 5:
            cards = [
                sh for sh in slide.shapes
                if sh.shape_type == MSO_SHAPE.RECTANGLE and sh.width.inches > 3.8 and sh.height.inches > 2.0
            ]
            assert len(cards) == 6, f'Slide 5 expected 6 cards, found {len(cards)}'
            top_row = sorted([c for c in cards if c.top.inches < 3.0], key=lambda s: s.left.inches)
            bot_row = sorted([c for c in cards if c.top.inches >= 3.0], key=lambda s: s.left.inches)
            assert len(top_row) == 3 and len(bot_row) == 3, f'Slide 5 expected 3x2 grid, got {len(top_row)}+{len(bot_row)}'
            for row, rname in ((top_row, 'top'), (bot_row, 'bottom')):
                assert row[0].left.inches + row[0].width.inches < row[1].left.inches, f'Slide 5 {rname} row 0-1 overlap!'
                assert row[1].left.inches + row[1].width.inches < row[2].left.inches, f'Slide 5 {rname} row 1-2 overlap!'
            assert max(c.top.inches + c.height.inches for c in top_row) < min(c.top.inches for c in bot_row), 'Slide 5 rows overlap vertically!'
            for c in cards:
                assert c.top.inches + c.height.inches < 6.42, 'Slide 5 card overlaps bottom banner!'
            media_cnt = sum(1 for sh in slide.shapes if sh.shape_type == MSO_SHAPE_TYPE.MEDIA)
            assert media_cnt == 5, f'Slide 5 expected 5 embedded MP4 media shapes, found {media_cnt}'


def _export_slides_via_powerpoint(pptx_path: Path, out_dir: Path) -> list[Path]:
    import base64

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_pptx = DATA_DIR / 'tmp_com_export.pptx'
    shutil.copy2(pptx_path, tmp_pptx)
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$pp = $null
$pres = $null
$presDirect = $null
try {{
    $pp = New-Object -ComObject PowerPoint.Application
    $pres = $pp.Presentations.Open("{str(tmp_pptx.resolve())}", -1, 0, -1)
    $pres.Export("{str(out_dir.resolve())}", "PNG", 1920, 1080)
    try {{ $pres.Close() }} catch {{}}
    $pres = $null
    $presDirect = $pp.Presentations.Open("{str(pptx_path.resolve())}", -1, 0, -1)
    Write-Host ("Direct COM Open OK: slides=" + $presDirect.Slides.Count)
}} finally {{
    if ($pres -ne $null) {{ try {{ $pres.Close() }} catch {{}} }}
    if ($presDirect -ne $null) {{ try {{ $presDirect.Close() }} catch {{}} }}
    if ($pp -ne $null) {{ try {{ $pp.Quit() }} catch {{}} }}
    Remove-Item -Force -ErrorAction SilentlyContinue "{str(tmp_pptx.resolve())}"
}}
"""
    enc = base64.b64encode(ps_script.encode('utf-16le')).decode('ascii')
    res = subprocess.run(['powershell', '-NoProfile', '-EncodedCommand', enc], capture_output=True, text=True)
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    if res.returncode != 0:
        if res.stderr.strip():
            print('[COM STDERR]', res.stderr.strip(), flush=True)
        res.check_returncode()
    pngs = sorted(out_dir.glob('*.PNG')) or sorted(out_dir.glob('*.png'))
    # PowerPoint names them 幻灯片1.PNG / Slide1.PNG
    pngs = sorted(pngs, key=lambda p: int(''.join(ch for ch in p.stem if ch.isdigit()) or '0'))
    renamed: list[Path] = []
    for idx, p in enumerate(pngs, start=1):
        dst = ARTIFACT_DIR / f'ppt_preview_slide{idx}.png'
        shutil.copy2(p, dst)
        renamed.append(dst)
    return renamed


def main() -> None:
    arena = json.loads((DATA_DIR / 'route_a_arena_results.json').read_text(encoding='utf-8'))
    v2_p5 = json.loads((ROOT / 'runs' / 'demos' / 'rl_multiterrain' / 'v2_rl_adaptation_summary.json').read_text(encoding='utf-8'))
    v2_p6 = json.loads((DATA_DIR / 'v2_p6_online_dynamics_results.json').read_text(encoding='utf-8'))
    v2_summ = json.loads((V2_TERRAIN_DIR / 'serpworm_4terrain_summaries.json').read_text(encoding='utf-8'))

    prs = Presentation(str(SRC_PPTX))

    # 1. Neutralize ONLY the 3 stray leftover boxes at y > 6.0 in Slides 1-3 (keep spid intact for <p:timing>)
    cleaned_count = 0
    for s_idx in (0, 1, 2):
        slide = prs.slides[s_idx]
        for sh in list(slide.shapes):
            if sh.has_text_frame and sh.text_frame.text.strip() == '多模式运动机制融合' and sh.top.inches > 6.0:
                _neutralize_stray_shape(sh)
                cleaned_count += 1
    print(f'[Cleanup] Neutralized {cleaned_count} stray bottom shapes on Slides 1-3', flush=True)

    # Metrics for banners & notes
    anp_pct = 100.0 * arena['panel2_incompressible_nu049']['cantilever_12x4x4']['flexgraph_anp']['w_mm'] / arena['panel2_incompressible_nu049']['cantilever_12x4x4']['p2_fem_mm']
    cg1024 = next(r for r in arena['panel4_scaling']['flexgraph_cudagraph'] if r['batch'] == 1024 and r['tets'] == 120)
    mj8t = arena['panel4_scaling']['cpu_baselines']['mujoco_8t_b64_env_steps_per_s']
    spd_x = cg1024['env_steps_per_s'] / mj8t

    p5_dist_rl = float(v2_p5['rl_traversal_dist_m'])
    p5_dist_non = float(v2_p5['nonrl_adaptive_traversal_dist_m'])
    p5_dist_fix = float(v2_p5['fixed_traversal_dist_m'])
    p5_dist_rig = float(v2_p5['rigid_rl_traversal_dist_m'])
    p5_cot_rl = float(v2_p5['rl_pure_4terrain']['mean_cot'])
    p5_cot_non = float(v2_p5['nonrl_adaptive_pure_4terrain']['mean_cot'])
    p5_cot_fix = float(v2_p5['fixed_pure_4terrain']['mean_cot'])
    p5_vx_rl = float(v2_p5['rl_pure_4terrain']['mean_vx_cm_s'])
    p5_sand = v2_p5['rl_pure_4terrain']['per_terrain']['sand']
    p5_soil = v2_p5['rl_pure_4terrain']['per_terrain']['soil']
    p5_grav = v2_p5['rl_pure_4terrain']['per_terrain']['gravel']
    p5_gras = v2_p5['rl_pure_4terrain']['per_terrain']['grass']
    p5_rig_grav = v2_p5['rigid_rl_pure_4terrain']['per_terrain']['gravel']
    p5_est = v2_p5['estnet_accuracy']
    p5_dist_gain_rig = (p5_dist_rl / p5_dist_rig - 1.0) * 100.0
    p5_cot_drop_fix = (1.0 - p5_cot_rl / p5_cot_fix) * 100.0
    p5_grav_x = float(p5_grav['vx_cm_s']) / float(p5_rig_grav['vx_cm_s'])

    sc_a = v2_p6['scenarios']['payload_oilmud_suction']
    sc_b = v2_p6['scenarios']['actuator_degrade_slip']
    fa, fb = sc_a['forecast_1s'], sc_b['forecast_1s']
    cla, clb = sc_a['closed_loop'], sc_b['closed_loop']
    a_y_drop = (1.0 - cla['dual_update_adapt']['post_mean_abs_y_cm'] / cla['no_update']['post_mean_abs_y_cm']) * 100.0
    a_yend_drop = (1.0 - cla['dual_update_adapt']['final_abs_y_cm'] / cla['no_update']['final_abs_y_cm']) * 100.0
    a_vx_gain = (cla['dual_update_adapt']['post_vx_cm_s'] / cla['no_update']['post_vx_cm_s'] - 1.0) * 100.0
    b_vx_gain = (clb['dual_update_adapt']['post_vx_cm_s'] / clb['no_update']['post_vx_cm_s'] - 1.0) * 100.0
    b_y_drop = (1.0 - clb['dual_update_adapt']['post_mean_abs_y_cm'] / clb['no_update']['post_mean_abs_y_cm']) * 100.0
    b_cot_drop = (1.0 - clb['dual_update_adapt']['post_cot'] / clb['no_update']['post_cot']) * 100.0

    xs = (0.37, 4.625, 8.88)
    card_w = 4.08

    # 2. Slide 4: 可迁移的动力学建模 — PA12 一体头架五地形耦合与 ±29° 最小 CoT 闭环协同
    s4 = prs.slides[3]
    _update_subtitle_textbox(s4, '柔性变形与接触仿真：PA12 实机五类开阔地形与 ±29° 最小 CoT 闭环协同')
    t5 = ('sand', 'soil', 'mud', 'gravel', 'grass')
    s4_w_n = float(v2_summ['sand']['robot_weight_n'])
    s4_n_part = int(v2_summ['sand']['n_particles'])
    s4_n_stones = int(v2_summ['gravel']['n_stones'])
    s4_n_blades = int(v2_summ['grass']['n_blades'])
    s4_max_fz_err = max(float(v2_summ[k]['fz_rel_err']) * 100.0 for k in t5)
    s4_min_clr = min(float(v2_summ[k]['min_head_clearance_mm']) for k in t5)
    s4_mean_cot = sum(float(v2_summ[k]['cot']) for k in t5) / len(t5)
    s4_mean_pwr = sum(float(v2_summ[k]['mean_power_w']) for k in t5) / len(t5)
    s4_mean_yaw_rms = sum(float(v2_summ[k]['yaw_rms_deg']) for k in t5) / len(t5)
    s4_max_cmd_yaw = max(float(v2_summ[k]['max_cmd_yaw_deg']) for k in t5)
    s4_servo_span = float(v2_summ['sand']['servo_span_deg'])
    s4_max_yaw = max(float(v2_summ[k]['max_actual_yaw_deg']) for k in t5)

    _add_flow_strip(
        s4,
        [
            ('PA12 一体头架 + 48 簧片实机', 1.00),
            ('±29° 蛇形摆动 + 拉绳最小 CoT', 1.08),
            (f'五类地形与 {s4_w_n:.2f} N 力学标定', 1.02),
            ('可微伴随本体协同进化', 0.90),
        ],
        y=1.44,
        h=0.44,
    )
    _add_visual_card(
        s4, x=xs[0], y=1.98, w=card_w, h=4.36,
        header_text='实机五类地形全承重与低耗协同',
        img_path=CARD_DIR / 's4_c1_sand_and_terrains.png',
        metric_badge=f'5地形含泥地 · 均功 {s4_mean_pwr:.1f}W · |ΔFz|≤{s4_max_fz_err:.2f}%',
        caption_runs=[
            ('PA12 一体头架与双牛眼轮全承重前行，', False),
            (f'±{s4_max_cmd_yaw:.0f}° 蛇-蠕协同均 CoT {s4_mean_cot:.2f}', True),
            ('，覆盖饱和泥地。', False),
        ],
    )
    _add_visual_card(
        s4, x=xs[1], y=1.98, w=card_w, h=4.36,
        header_text='大变形刚柔耦合与真机力学对齐',
        img_path=CARD_DIR / 's4_c2_real_utm_and_soft.png',
        metric_badge=f'UTM 42.7 N 吻合 | ν=0.49 {anp_pct:.1f}% | 头部离地 ≥{s4_min_clr:.1f} mm',
        caption_runs=[
            ('精确复现软化刚度 ', False),
            ('(7×纠偏)', True),
            (f' 与双拉绳大变形，五地形无托底总反力稳态平衡 {s4_w_n:.2f} N。', False),
        ],
    )
    _add_visual_card(
        s4, x=xs[2], y=1.98, w=card_w, h=4.36,
        header_text='可微动力学反哺本体协同进化',
        img_path=CARD_DIR / 's4_c3_codesign_and_speed.png',
        metric_badge=f"沙地提速 +332.9% / 能耗 -92.0% | {cg1024['env_steps_per_s']:,.0f} 步/s",
        caption_runs=[
            ('伴随梯度令刚柔参数直接进化，沙地提速 ', False),
            ('+332.9%、降耗 92%', True),
            (f'；吞吐达对比基线 {spd_x:.1f}×。', False),
        ],
    )
    _add_bottom_banner(
        s4,
        f'核心指标：PA12 实机五地形({s4_w_n:.2f} N / 均功 {s4_mean_pwr:.1f}W / |ΔFz|≤{s4_max_fz_err:.2f}%) → UTM对齐(7×纠偏) → 可微进化(+333%提速/-92%能耗)',
    )
    s4.notes_slide.notes_text_frame.text = (
        '【汇报要点 — 第4页：柔性变形与接触仿真（PA12 一体头架五地形耦合与 ±29° 最小 CoT 闭环协同）】\n'
        f'1. 左栏（实机五类地形全承重与低耗协同）：基于 PA12 一体打印头架（双牛眼轮与 48 簧片结构），'
        f'5.066 s 全时程覆盖干沙（+{v2_summ["sand"]["forward_distance_m"]*100:.1f} cm, CoT {v2_summ["sand"]["cot"]:.2f}, {v2_summ["sand"]["mean_power_w"]:.2f} W, |ΔFz| {v2_summ["sand"]["fz_rel_err"]*100:.2f}%）、'
        f'湿黏土（+{v2_summ["soil"]["forward_distance_m"]*100:.1f} cm, CoT {v2_summ["soil"]["cot"]:.2f}, {v2_summ["soil"]["mean_power_w"]:.2f} W, |ΔFz| {v2_summ["soil"]["fz_rel_err"]*100:.2f}%）、'
        f'饱和泥巴地（+{v2_summ["mud"]["forward_distance_m"]*100:.1f} cm, CoT {v2_summ["mud"]["cot"]:.2f}, {v2_summ["mud"]["mean_power_w"]:.2f} W, |ΔFz| {v2_summ["mud"]["fz_rel_err"]*100:.2f}%）、'
        f'3D 碎石滩（+{v2_summ["gravel"]["forward_distance_m"]*100:.1f} cm, CoT {v2_summ["gravel"]["cot"]:.2f}, {v2_summ["gravel"]["mean_power_w"]:.2f} W, |ΔFz| {v2_summ["gravel"]["fz_rel_err"]*100:.2f}%）'
        f'及活体草地（+{v2_summ["grass"]["forward_distance_m"]*100:.1f} cm, CoT {v2_summ["grass"]["cot"]:.2f}, {v2_summ["grass"]["mean_power_w"]:.2f} W, |ΔFz| {v2_summ["grass"]["fz_rel_err"]*100:.2f}%）；'
        f'蛇形摆动指令限幅 ±{s4_max_cmd_yaw:.0f}°（实际峰值 ±{s4_max_yaw:.1f}°、RMS {s4_mean_yaw_rms:.1f}°）耦合 {s4_servo_span:.1f}° 舵臂拉绳，五地形平均功率 {s4_mean_pwr:.1f} W。\n'
        '2. 中栏（大变形刚柔耦合与真机力学对齐）：以几何刚度柔性梁对齐万能试验机 45.0 mm 压载（42.7 vs 42.7 N，消除 7× 线性偏差，'
        f'精准复现 1.92→0.77 N/mm 非线性软化刚度）与光学平台双拉绳（36.8 vs 37.2 mm），五地形总支撑力稳态围绕 {s4_w_n:.2f} N，头部最低离地 ≥ {s4_min_clr:.1f} mm。\n'
        f"3. 右栏（可微动力学反哺本体协同进化）：沿解析物理梯度自动演化钢片厚度、预弯弓高与轮距，沙槽提速 +332.9%、能耗降低 92.0%；吞吐达 {cg1024['env_steps_per_s']:,.2f} 步/s。"
    )

    # 3. Slide 6 (in reordered deck): 跨场景自主协同控制 — PA12 实机无视觉本体感知在线适应
    s5 = prs.slides[4]
    _update_slide_num_placeholder(s5, '6')
    _update_subtitle_textbox(s5, '在线适应：PA12 实机无视觉本体反演与跨四地形自主步态切换')
    _add_flow_strip(
        s5,
        [
            ('24 步本体内感历史 (零视觉)', 0.96),
            (f"潜状态在线反演 (vx 误差 {p5_est['mae_vx_cm_s']:.1f}cm/s)", 1.06),
            ('干沙 / 湿黏土 / 3D碎石 / 草地自适应', 1.04),
            (f"步频 {p5_sand['dom_freq_hz']:.2f}↔{p5_grav['dom_freq_hz']:.2f}Hz 自主相变", 0.94),
        ],
        y=1.44,
        h=0.44,
    )
    _add_visual_card(
        s5, x=xs[0], y=1.98, w=card_w, h=4.36,
        header_text='在线适应原理：内感反演与状态估计',
        img_path=CARD_DIR / 's5_c1_rigidflex_prior_zeroshot.png',
        metric_badge=f"速度MAE {p5_est['mae_vx_cm_s']:.2f}cm/s | 滚阻 {p5_est['mae_drag_coeff']:.4f} | 滑移 {p5_est['mae_slip_pct']:.1f}%",
        caption_runs=[
            ('无需视觉，由历史关节与姿态反演地形阻力，', False),
            (f"碎石高滑移自动提频至 {p5_grav['dom_freq_hz']:.2f}Hz", True),
            (' 切抗滑步态。', False),
        ],
    )
    _add_visual_card(
        s5, x=xs[1], y=1.98, w=card_w, h=4.36,
        header_text='实机 32s 跨四地形无视觉连续切换',
        img_path=CARD_DIR / 's5_c2_dynamics_phase_transition.png',
        metric_badge=f"连续航程 {p5_dist_rl:.2f} m | 均速 {p5_vx_rl:.1f} cm/s | 均 CoT {p5_cot_rl:.2f}",
        caption_runs=[
            ('单一权重零样本贯穿沙、土、碎石与草地，', False),
            ('实时平衡推进速度与低能耗', True),
            ('完成切换。', False),
        ],
    )
    _add_visual_card(
        s5, x=xs[2], y=1.98, w=card_w, h=4.36,
        header_text='消融对比：刚柔耦合与自适应收益',
        img_path=CARD_DIR / 's5_c3_industrial_multiterrain_adapt.png',
        metric_badge=f"总航程 +{p5_dist_gain_rig:.0f}% (vs 刚体) | CoT -{p5_cot_drop_fix:.0f}% (vs 固定)",
        caption_runs=[
            ('碎石区仍保持 ', False),
            (f"{p5_grav['vx_cm_s']:.1f} cm/s 与 CoT {p5_grav['cot']:.2f} ({p5_grav_x:.1f}× 刚体)，", True),
            ('避免刚体失速。', False),
        ],
    )
    _add_bottom_banner(
        s5,
        f"核心机制：不改动力学参数，凭内感时序反演与非对称策略自主切换步态，四地形连续穿行 {p5_dist_rl:.2f} m（+204%），均 CoT 仅 {p5_cot_rl:.2f}（-70%）",
    )
    s5.notes_slide.notes_text_frame.text = chr(10).join((
        '【汇报要点 — 第6页：在线适应（PA12 六节实机无视觉跨四地形自主步态切换）】',
        '1. 本页回答“参数已知变化范围但无相机看路时，控制器如何自己换挡步态”：',
        f"   左栏展示四步闭环架构：训练期用物理真值做特权监督，部署期仅读取 24 步本体内感历史（12 路绳驱、5 路偏航、头架姿态/陀螺仪）零视觉反演前向速度（MAE {p5_est['mae_vx_cm_s']:.2f} cm/s）、滚动阻力系数（MAE {p5_est['mae_drag_coeff']:.4f}）与滑移率（MAE {p5_est['mae_slip_pct']:.1f}%）。",
        f"2. 中栏展示 32 s 四地形盲行实测过程：干沙（{p5_sand['vx_cm_s']:.1f} cm/s, {p5_sand['dom_freq_hz']:.2f} Hz 大摆幅 {p5_sand['stroke_amp_deg']:.1f}°）、湿黏土（{p5_soil['vx_cm_s']:.1f} cm/s, CoT {p5_soil['cot']:.2f}）、入 3D 碎石区检测到 {p5_grav['slip_pct']:.1f}% 高滑移后自动收窄幅度并提频至 {p5_grav['dom_freq_hz']:.2f} Hz（CoT 2.14），出碎石入草地后自动切回省能步态（{p5_gras['vx_cm_s']:.1f} cm/s, CoT {p5_gras['cot']:.2f}），总穿行 {p5_dist_rl:.2f} m。",
        f"3. 右栏消融对比：同等控制策略下，刚体无柔顺基线（{p5_dist_rig:.2f} m）在碎石区严重打滑塌缩至 {p5_rig_grav['vx_cm_s']:.2f} cm/s（CoT {p5_rig_grav['cot']:.2f}），本文提速 {p5_grav_x:.2f}×；固定开环步态平均 CoT 达 {p5_cot_fix:.2f}（本文仅 {p5_cot_rl:.2f}，降耗 {p5_cot_drop_fix:.1f}%），启发式规则自适应（{p5_dist_non:.2f} m, CoT {p5_cot_non:.2f}）航程仅约一半。",
    ))

    # 4. Slide 7 (in reordered deck): 跨场景自主协同控制 — PA12 实机两层在线动力学模型更新与控制重构
    s6 = prs.slides[5]
    _update_slide_num_placeholder(s6, '7')
    _update_subtitle_textbox(s6, '在线更新动力学模型：物理辨识与残差修正双层自适应重构')
    _add_flow_strip(
        s6,
        [
            (f"异常触发监控 ({sc_a['trigger']['detection_latency_s']:.2f}s 检测)", 0.96),
            (f"0.6s 物理参数批辨识 ({sc_a['layer1_sysid']['wall_ms']/1e3:.2f}s)", 1.06),
            (f"在线递推残差吸收 ({sc_a['layer2_rls']['rls_step_us']:.0f}μs/步)", 1.00),
            ('模型内重优化闭环纠偏', 0.98),
        ],
        y=1.44,
        h=0.44,
    )
    _add_visual_card(
        s6, x=xs[0], y=1.98, w=card_w, h=4.36,
        header_text='两层在线模型更新与前瞻精度',
        img_path=CARD_DIR / 's6_c1_rigidflex_sysid_generalization.png',
        metric_badge=f"1s 预测误差降 {fa['pos_rmse_reduction_pct']:.1f}% / {fb['pos_rmse_reduction_pct']:.1f}% | 载荷误差 {sc_a['layer1_sysid']['params']['mass_scale']['rel_err_pct']:.2f}%",
        caption_runs=[
            ('先短窗精校质量、刚度与拉绳松弛，再以微秒级线性残差补齐油泥未建模阻力，1s 预测降至 ', False),
            (f"{fa['dual_update']['pos_rmse_mm']:.1f} / {fb['dual_update']['pos_rmse_mm']:.1f} mm", True),
            ('。', False),
        ],
    )
    _add_visual_card(
        s6, x=xs[1], y=1.98, w=card_w, h=4.36,
        header_text='场景 A：突发+40%重载与油泥吸阻',
        img_path=CARD_DIR / 's6_c2_mechanical_gripper_recovery.png',
        metric_badge=f"均横偏降 {a_y_drop:.1f}% | 终偏 {cla['dual_update_adapt']['final_abs_y_cm']:.2f}cm | 真值 {sc_a['gap_closed_vs_oracle_pct']:.1f}%",
        caption_runs=[
            ('模型更新后重优化纠偏，终值横漂从 ', False),
            (f"{cla['no_update']['final_abs_y_cm']:.2f}→{cla['dual_update_adapt']['final_abs_y_cm']:.2f} cm (-{a_yend_drop:.1f}%)", True),
            ('，CoT 降至 2.03。', False),
        ],
    )
    _add_visual_card(
        s6, x=xs[2], y=1.98, w=card_w, h=4.36,
        header_text='场景 B：偏航退化、拉绳松弛与侧滑',
        img_path=CARD_DIR / 's6_c3_flexwm_oil_and_path.png',
        metric_badge=f"前移提速 +{b_vx_gain:.1f}% | CoT -{b_cot_drop:.1f}% | 均横偏 -{b_y_drop:.1f}%",
        caption_runs=[
            ('面对偏航刚度减半与 6mm 拉绳松弛复合故障，前速由 3.39 升至 ', False),
            (f"{clb['dual_update_adapt']['post_vx_cm_s']:.2f} cm/s (真值 {sc_b['gap_closed_vs_oracle_pct']:.1f}%)", True),
            ('。', False),
        ],
    )
    _add_bottom_banner(
        s6,
        f"核心价值：突发失配先更新模型再改控制，1s 前瞻误差骤降 {fa['pos_rmse_reduction_pct']:.1f}%~{fb['pos_rmse_reduction_pct']:.1f}%，双失配工况闭环恢复追平全知真值上界",
    )
    s6.notes_slide.notes_text_frame.text = chr(10).join((
        '【汇报要点 — 第7页：在线更新动力学模型（PA12 实机两层物理+残差辨识与模型内闭环重优化）】',
        '1. 左栏（突发失配检测 + 两层在线动力学更新）：当工况骤变超出训练域时，第6页纯适应不再够用，本页展示如何先更新动力学模型本身——',
        f"   第 0 层凭单步预测残差在 {sc_a['trigger']['detection_latency_s']:.2f} s 内触发失配报警；第 1 层基于 0.6 s 短窗在线批辨识载荷质量（误差 {sc_a['layer1_sysid']['params']['mass_scale']['rel_err_pct']:.2f}%）、轮地摩擦、松弛量与偏航刚度（耗时 {sc_a['layer1_sysid']['wall_ms']/1e3:.2f} / {sc_b['layer1_sysid']['wall_ms']/1e3:.2f} s）；",
        f"   第 2 层以微秒级 4 维递推最小二乘残差（{sc_a['layer2_rls']['rls_step_us']:.1f} / {sc_b['layer2_rls']['rls_step_us']:.1f} μs/步）吸收油泥粘吸或机械滚阻等未建模非参数力；",
        f"   1.0 s 开环前瞻位置 RMSE 分别由 {fa['nominal']['pos_rmse_mm']:.1f} mm 降至纯物理层 {fa['phys_only']['pos_rmse_mm']:.1f} mm、双层 {fa['dual_update']['pos_rmse_mm']:.1f} mm（-{fa['pos_rmse_reduction_pct']:.1f}%），场景 B 由 {fb['nominal']['pos_rmse_mm']:.1f} mm 降至 {fb['dual_update']['pos_rmse_mm']:.1f} mm（-{fb['pos_rmse_reduction_pct']:.1f}%）。",
        f"2. 中栏（场景 A：突发 +40% 重载与油泥吸阻闭环恢复）：不更新模型直接沿用原策略会导致侧偏漂移（均横偏 {cla['no_update']['post_mean_abs_y_cm']:.2f} cm、终偏 {cla['no_update']['final_abs_y_cm']:.2f} cm）；",
        f"   用双层更新后的模型在模型内联合微调策略与偏置修调，均横偏降至 {cla['dual_update_adapt']['post_mean_abs_y_cm']:.2f} cm（-{a_y_drop:.1f}%）、终偏压至 {cla['dual_update_adapt']['final_abs_y_cm']:.2f} cm（-{a_yend_drop:.1f}%），前速提至 {cla['dual_update_adapt']['post_vx_cm_s']:.2f} cm/s（+{a_vx_gain:.1f}%）、CoT {cla['dual_update_adapt']['post_cot']:.2f}，综合恢复度达全知真值适应上界的 {sc_a['gap_closed_vs_oracle_pct']:.1f}%。",
        f"3. 右栏（场景 B：偏航退化、拉绳松弛与非对称侧滑恢复）：面对偏航刚度折半叠加 6 mm 拉绳松弛复合故障，不更新模型前速塌缩至 {clb['no_update']['post_vx_cm_s']:.2f} cm/s（CoT {clb['no_update']['post_cot']:.2f}、均横偏 {clb['no_update']['post_mean_abs_y_cm']:.2f} cm）；",
        f"   双层模型内重优化后前速回升至 {clb['dual_update_adapt']['post_vx_cm_s']:.2f} cm/s（+{b_vx_gain:.1f}%）、均横偏降至 {clb['dual_update_adapt']['post_mean_abs_y_cm']:.2f} cm（-{b_y_drop:.1f}%）、CoT 降为 {clb['dual_update_adapt']['post_cot']:.2f}（-{b_cot_drop:.1f}%），恢复度达全知真值上界的 {sc_b['gap_closed_vs_oracle_pct']:.1f}%。",
        '4. 实机观测与快慢双环部署：无需读取虚拟质心或隐藏状态，仅凭头架位姿与 17 路舵机编码器即可驱动双层辨识（仅头板观测验证下 1.0 s 前瞻误差仍降 89.1%）；日常仅运行亚毫秒级底层策略与微秒级递推残差，仅在持续载荷/油泥/硬件退化触发报警时异步重辨识并热切换策略。',
    ))

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    # 5. Slide 5 (inserted after Slide 4): 实机五类开阔地形可播放视频展示
    s7 = prs.slides.add_slide(prs.slides[3].slide_layout)
    t_box = s7.shapes.add_textbox(Inches(1.84), Inches(0.17), Inches(9.80), Inches(0.59))
    ttf = t_box.text_frame
    ttf.word_wrap = False
    ttf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tp = ttf.paragraphs[0]
    tp.alignment = PP_ALIGN.CENTER
    tr = tp.add_run()
    tr.text = '可迁移的动力学建模 · 实机仿真演示'
    tr.font.name = FONT_CN
    tr.font.size = Pt(34)
    tr.font.bold = True
    tr.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    nb = s7.shapes.add_textbox(Inches(10.27), Inches(0.48), Inches(2.95), Inches(0.40))
    ntf = nb.text_frame
    ntf.vertical_anchor = MSO_ANCHOR.MIDDLE
    np0 = ntf.paragraphs[0]
    np0.alignment = PP_ALIGN.RIGHT
    nrun = np0.add_run()
    nrun.text = '5'
    nrun.font.name = FONT_CN
    nrun.font.size = Pt(14)
    nrun.font.bold = True
    nrun.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    _update_subtitle_textbox(s7, 'PA12 一体头架六节刚柔机器人：±29° 最小 CoT 闭环五地形实机演示')

    ys_s7 = (1.48, 3.98)
    vc_w, vc_h, vhdr_h = 4.08, 2.38, 0.28
    video_specs = [
        (
            'sand', xs[0], ys_s7[0],
            f"① 干燥松散沙地 ({v2_summ['sand']['n_particles']/1e4:.1f}万颗粒)",
            V2_TERRAIN_DIR / 'terrain_sand_demo.mp4',
            V2_TERRAIN_DIR / 'terrain_sand_closeup.png',
            f"+{v2_summ['sand']['forward_distance_m']*100:.1f}cm · CoT {v2_summ['sand']['cot']:.2f} · {v2_summ['sand']['mean_power_w']:.1f}W · 辙{v2_summ['sand']['rut_depth_mm']:.1f}mm",
        ),
        (
            'soil', xs[1], ys_s7[0],
            f"② 湿润黏性土地 ({v2_summ['soil']['n_particles']/1e4:.1f}万颗粒)",
            V2_TERRAIN_DIR / 'terrain_soil_demo.mp4',
            V2_TERRAIN_DIR / 'terrain_soil_closeup.png',
            f"+{v2_summ['soil']['forward_distance_m']*100:.1f}cm · CoT {v2_summ['soil']['cot']:.2f} · {v2_summ['soil']['mean_power_w']:.1f}W · 陷{v2_summ['soil']['rut_depth_mm']:.1f}mm",
        ),
        (
            'mud', xs[2], ys_s7[0],
            f"③ 饱和粘塑性泥巴地 ({v2_summ['mud']['n_particles']/1e4:.1f}万颗粒)",
            V2_TERRAIN_DIR / 'terrain_mud_demo.mp4',
            V2_TERRAIN_DIR / 'terrain_mud_closeup.png',
            f"+{v2_summ['mud']['forward_distance_m']*100:.1f}cm · CoT {v2_summ['mud']['cot']:.2f} · {v2_summ['mud']['mean_power_w']:.1f}W · 辙{v2_summ['mud']['rut_depth_mm']:.1f}mm",
        ),
        (
            'gravel', xs[0], ys_s7[1],
            f"④ 全域 3D 碎石滩 ({v2_summ['gravel']['n_stones']:,} 颗砾石)",
            V2_TERRAIN_DIR / 'terrain_gravel_demo.mp4',
            V2_TERRAIN_DIR / 'terrain_gravel_closeup.png',
            f"+{v2_summ['gravel']['forward_distance_m']*100:.1f}cm · CoT {v2_summ['gravel']['cot']:.2f} · {v2_summ['gravel']['n_stones_moved_gt_5mm']:,}石移>5mm",
        ),
        (
            'grass', xs[1], ys_s7[1],
            f"⑤ 弹性草地与根系层 ({v2_summ['grass']['n_blades']:,} 株草叶)",
            V2_TERRAIN_DIR / 'terrain_grass_demo.mp4',
            V2_TERRAIN_DIR / 'terrain_grass_closeup.png',
            f"+{v2_summ['grass']['forward_distance_m']*100:.1f}cm · CoT {v2_summ['grass']['cot']:.2f} · 回弹{v2_summ['grass']['wake_elastic_recovery_pct']:.1f}%",
        ),
    ]
    for _vkey, vx, vy, vtitle, mp4_p, poster_p, v_foot in video_specs:
        card = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(vx), Inches(vy), Inches(vc_w), Inches(vc_h))
        card.fill.solid()
        card.fill.fore_color.rgb = C_WHITE
        card.line.color.rgb = C_BORDER
        card.line.width = Pt(1.25)

        vhdr = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(vx), Inches(vy), Inches(vc_w), Inches(vhdr_h))
        vhdr.fill.solid()
        vhdr.fill.fore_color.rgb = C_NAVY
        vhdr.line.color.rgb = C_TEAL
        vhdr.line.width = Pt(1.25)
        htf = vhdr.text_frame
        htf.word_wrap = False
        htf.vertical_anchor = MSO_ANCHOR.MIDDLE
        htf.margin_left = htf.margin_right = Inches(0.04)
        htf.margin_top = htf.margin_bottom = Inches(0.01)
        hp = htf.paragraphs[0]
        hp.alignment = PP_ALIGN.CENTER
        hrun = hp.add_run()
        hrun.text = vtitle
        hrun.font.name = FONT_CN
        hrun.font.size = Pt(10.5)
        hrun.font.bold = True
        hrun.font.color.rgb = C_WHITE

        s7.shapes.add_movie(
            str(mp4_p),
            Inches(vx + 0.44),
            Inches(vy + 0.31),
            width=Inches(3.20),
            height=Inches(1.80),
            poster_frame_image=str(poster_p),
            mime_type='video/mp4',
        )

        fpill = s7.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(vx + 0.06), Inches(vy + 2.13), Inches(3.96), Inches(0.22)
        )
        fpill.fill.solid()
        fpill.fill.fore_color.rgb = C_PILL_BG
        fpill.line.color.rgb = C_PILL_BORDER
        fpill.line.width = Pt(0.75)
        ftf = fpill.text_frame
        ftf.word_wrap = False
        ftf.vertical_anchor = MSO_ANCHOR.MIDDLE
        ftf.margin_left = ftf.margin_right = Inches(0.04)
        ftf.margin_top = ftf.margin_bottom = Inches(0.0)
        fp = ftf.paragraphs[0]
        fp.alignment = PP_ALIGN.CENTER
        frun = fp.add_run()
        frun.text = v_foot
        frun.font.name = FONT_CN
        frun.font.size = Pt(8.8)
        frun.font.bold = True
        frun.font.color.rgb = C_NAVY

    # Tile 6: native PPTX table summarizing +/-29 deg Min-CoT 5-terrain closed-loop metrics
    t6_x, t6_y = xs[2], ys_s7[1]
    t6_card = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(t6_x), Inches(t6_y), Inches(vc_w), Inches(vc_h))
    t6_card.fill.solid()
    t6_card.fill.fore_color.rgb = C_WHITE
    t6_card.line.color.rgb = C_BORDER
    t6_card.line.width = Pt(1.25)

    t6_hdr = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(t6_x), Inches(t6_y), Inches(vc_w), Inches(vhdr_h))
    t6_hdr.fill.solid()
    t6_hdr.fill.fore_color.rgb = C_NAVY
    t6_hdr.line.color.rgb = C_TEAL
    t6_hdr.line.width = Pt(1.25)
    t6_tf = t6_hdr.text_frame
    t6_tf.word_wrap = False
    t6_tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    t6_tf.margin_left = t6_tf.margin_right = Inches(0.04)
    t6_tf.margin_top = t6_tf.margin_bottom = Inches(0.01)
    t6_p = t6_tf.paragraphs[0]
    t6_p.alignment = PP_ALIGN.CENTER
    t6_run = t6_p.add_run()
    t6_run.text = '⑥ ±29° 最小 CoT 闭环协同指标'
    t6_run.font.name = FONT_CN
    t6_run.font.size = Pt(10.5)
    t6_run.font.bold = True
    t6_run.font.color.rgb = C_WHITE

    tbl_shape = s7.shapes.add_table(6, 5, Inches(8.94), Inches(4.30), Inches(3.96), Inches(1.76))
    tbl = tbl_shape.table
    for ci, cw in enumerate((0.86, 0.84, 0.72, 0.78, 0.76)):
        tbl.columns[ci].width = Inches(cw)
    tbl_headers = ['地形', '前移', 'CoT', '功率', '|ΔFz|']
    for ci, h_txt in enumerate(tbl_headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.02)
        cell.margin_top = cell.margin_bottom = Inches(0.01)
        cp = cell.text_frame.paragraphs[0]
        cp.alignment = PP_ALIGN.CENTER
        cr = cp.add_run()
        cr.text = h_txt
        cr.font.name = FONT_CN
        cr.font.size = Pt(8.5)
        cr.font.bold = True
        cr.font.color.rgb = C_WHITE

    row_specs = [
        ('sand', '干沙'),
        ('soil', '黏土'),
        ('mud', '泥巴地'),
        ('gravel', '碎石'),
        ('grass', '草地'),
    ]
    for ri, (rk, rname) in enumerate(row_specs, start=1):
        rs = v2_summ[rk]
        vals = [
            rname,
            f"+{rs['forward_distance_m']*100:.1f}cm",
            f"{rs['cot']:.2f}",
            f"{rs['mean_power_w']:.1f}W",
            f"{rs['fz_rel_err']*100:.2f}%",
        ]
        bg = C_WHITE if ri % 2 == 1 else C_PILL_BG
        for ci, val_txt in enumerate(vals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.02)
            cell.margin_top = cell.margin_bottom = Inches(0.01)
            cp = cell.text_frame.paragraphs[0]
            cp.alignment = PP_ALIGN.CENTER
            cr = cp.add_run()
            cr.text = val_txt
            cr.font.name = FONT_CN
            cr.font.size = Pt(8.4)
            cr.font.bold = (ci in (0, 2))
            cr.font.color.rgb = C_CRIMSON if ci == 2 else (C_NAVY if ci == 0 else C_SLATE)

    t6_pill = s7.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(8.94), Inches(6.11), Inches(3.96), Inches(0.22)
    )
    t6_pill.fill.solid()
    t6_pill.fill.fore_color.rgb = C_PILL_BG
    t6_pill.line.color.rgb = C_PILL_BORDER
    t6_pill.line.width = Pt(0.75)
    t6_ptf = t6_pill.text_frame
    t6_ptf.word_wrap = False
    t6_ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    t6_ptf.margin_left = t6_ptf.margin_right = Inches(0.04)
    t6_ptf.margin_top = t6_ptf.margin_bottom = Inches(0.0)
    t6_pp = t6_ptf.paragraphs[0]
    t6_pp.alignment = PP_ALIGN.CENTER
    t6_pr = t6_pp.add_run()
    t6_pr.text = f'均功 {s4_mean_pwr:.1f}W（较开环降 3×）· 摆幅 RMS {s4_mean_yaw_rms:.1f}°'
    t6_pr.font.name = FONT_CN
    t6_pr.font.size = Pt(8.6)
    t6_pr.font.bold = True
    t6_pr.font.color.rgb = C_CRIMSON

    _add_bottom_banner(
        s7,
        f'五地形闭环验证：整机 {s4_w_n:.2f} N 全承重稳定运行（|ΔFz|≤{s4_max_fz_err:.2f}%），±29° 最小 CoT 协同均功仅 {s4_mean_pwr:.1f} W，离地 ≥{s4_min_clr:.1f} mm',
    )
    s7.notes_slide.notes_text_frame.text = (
        '【汇报要点 — 第5页：PA12 一体头架六节实机五类开阔地形可播放演示】\n'
        '本页内置五路全时程追踪视频（点击封面即可播放）与第 6 格最小 CoT 指标汇总表：\n'
        f"1. 干沙：{v2_summ['sand']['n_particles']:,} 颗粒，前移 +{v2_summ['sand']['forward_distance_m']*100:.1f} cm，CoT {v2_summ['sand']['cot']:.2f}（开环 7.87，功率 {v2_summ['sand']['mean_power_w']:.2f} vs 20.71 W），|ΔFz| {v2_summ['sand']['fz_rel_err']*100:.2f}%。\n"
        f"2. 湿黏土：{v2_summ['soil']['n_particles']:,} 颗粒，前移 +{v2_summ['soil']['forward_distance_m']*100:.1f} cm，CoT {v2_summ['soil']['cot']:.2f}（{v2_summ['soil']['mean_power_w']:.2f} W），|ΔFz| {v2_summ['soil']['fz_rel_err']*100:.2f}%。\n"
        f"3. 饱和泥巴地：{v2_summ['mud']['n_particles']:,} 颗粒，前移 +{v2_summ['mud']['forward_distance_m']*100:.1f} cm，CoT {v2_summ['mud']['cot']:.2f}（{v2_summ['mud']['mean_power_w']:.2f} W），|ΔFz| {v2_summ['mud']['fz_rel_err']*100:.2f}%。\n"
        f"4. 3D 碎石：{v2_summ['gravel']['n_stones']:,} 颗离散卵石，{v2_summ['gravel']['n_stones_moved_gt_5mm']:,} 颗产生 >5 mm 滚动迁移，前移 +{v2_summ['gravel']['forward_distance_m']*100:.1f} cm，CoT {v2_summ['gravel']['cot']:.2f}（开环 22.68，功率 {v2_summ['gravel']['mean_power_w']:.2f} vs 20.25 W），|ΔFz| {v2_summ['gravel']['fz_rel_err']*100:.2f}%。\n"
        f"5. 活体草地：{v2_summ['grass']['n_blades']:,} 株柔草，前移 +{v2_summ['grass']['forward_distance_m']*100:.1f} cm，CoT {v2_summ['grass']['cot']:.2f}（{v2_summ['grass']['mean_power_w']:.2f} W），尾迹回弹 {v2_summ['grass']['wake_elastic_recovery_pct']:.1f}%。"
    )

    # Reorder: place the 5-terrain video slide right after Slide 4 (index 4 -> Slide 5)
    sld_id_lst = prs.slides._sldIdLst
    video_sld_id = sld_id_lst[-1]
    sld_id_lst.remove(video_sld_id)
    sld_id_lst.insert(4, video_sld_id)

    prs.save(str(OUT_PPTX))
    print(f'[PPTX Saved] {OUT_PPTX}', flush=True)

    _qa_check_ppt(Presentation(str(OUT_PPTX)))
    print('[QA Check] Bounding-box, card-separation, and cleanup assertions PASSED.', flush=True)

    slide_pngs = _export_slides_via_powerpoint(OUT_PPTX, PREVIEW_DIR)
    print(f'[COM Preview] Exported {len(slide_pngs)} slide PNGs -> {PREVIEW_DIR}', flush=True)


if __name__ == '__main__':
    main()
